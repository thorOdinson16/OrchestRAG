"""
main.py
CLI entry point for the support triage agent.

Usage:
    python main.py
    python main.py --tickets ../support_tickets/support_tickets.csv
    python main.py --rebuild-index   # force rebuild BM25 index from scratch
    python main.py --dry-run         # process only first 5 tickets
    python main.py --verbose         # show detailed per-ticket metrics
"""

import os
import sys
import json
import argparse
import csv
import time
from pathlib import Path
from collections import Counter

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

# ── path setup so imports work from any cwd ────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from indexer import build_index
from pipeline import process_ticket

# ── defaults ───────────────────────────────────────────────────────────────
ROOT_DIR        = Path(__file__).parent.parent
TICKETS_PATH    = ROOT_DIR / "support_tickets" / "support_tickets.csv"
OUTPUT_PATH     = ROOT_DIR / "support_tickets" / "output.csv"
METRICS_PATH    = ROOT_DIR / "support_tickets" / "metrics.json"

OUTPUT_COLUMNS  = ["issue", "subject", "company", "response", "product_area",
                   "status", "request_type", "justification"]


def parse_args():
    parser = argparse.ArgumentParser(description="Support Triage Agent")
    parser.add_argument("--tickets",       default=str(TICKETS_PATH), help="Path to input CSV")
    parser.add_argument("--output",        default=str(OUTPUT_PATH),  help="Path to output CSV")
    parser.add_argument("--metrics",       default=str(METRICS_PATH), help="Path to metrics JSON")
    parser.add_argument("--rebuild-index", action="store_true",       help="Force rebuild BM25 index")
    parser.add_argument("--dry-run",       action="store_true",       help="Process only first 5 tickets")
    parser.add_argument("--verbose",       action="store_true",       help="Show detailed per-ticket metrics")
    return parser.parse_args()


def load_tickets(path: str, dry_run: bool = False) -> list:
    """Load tickets from CSV. Returns list of dicts with issue, subject, company."""
    tickets = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tickets.append({
                "issue":   row.get("Issue", row.get("issue", "")).strip(),
                "subject": row.get("Subject", row.get("subject", "")).strip(),
                "company": row.get("Company", row.get("company", "")).strip(),
            })
    if dry_run:
        print(f"[main] Dry-run mode: limiting to first 5 tickets.")
        tickets = tickets[:5]
    return tickets


def write_output(results: list, path: str):
    """Write processed results to CSV."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(results)
    print(f"\n[main] Results written to {path}")


def compute_metrics(results: list, processing_time: float,
                    all_metrics: list, api_errors: int) -> dict:
    """Compute aggregate metrics from all processed tickets."""
    total = len(results)
    if total == 0:
        return {"total_tickets": 0}

    status_counts = Counter(r["status"] for r in results)
    request_type_counts = Counter(r["request_type"] for r in results)
    product_area_counts = Counter(r["product_area"] for r in results)

    safety_blocks = sum(1 for m in all_metrics if m.get("safety_short_circuit"))
    low_confidence = sum(1 for m in all_metrics if m.get("escalated_on_confidence"))
    llm_calls = sum(1 for m in all_metrics if m.get("llm_called"))
    llm_successes = sum(1 for m in all_metrics if m.get("llm_succeeded"))
    llm_failures = llm_calls - llm_successes

    avg_chunks = (
        sum(m.get("chunks_retrieved", 0) for m in all_metrics) / total
    )
    avg_bm25_score = (
        sum(m.get("top_bm25_score", 0.0) for m in all_metrics) / total
    )

    return {
        "total_tickets": total,
        "processing_time_seconds": round(processing_time, 2),
        "tickets_per_second": round(total / processing_time, 2) if processing_time > 0 else 0,
        "status_distribution": dict(status_counts),
        "request_type_distribution": dict(request_type_counts),
        "product_area_distribution": dict(product_area_counts),
        "safety_blocks": safety_blocks,
        "low_confidence_escalations": low_confidence,
        "llm_calls": llm_calls,
        "llm_successes": llm_successes,
        "llm_failures": llm_failures,
        "api_errors": api_errors,
        "average_chunks_retrieved": round(avg_chunks, 1),
        "average_top_bm25_score": round(avg_bm25_score, 3),
    }


def print_metrics(metrics: dict, api_errors: int):
    """Pretty-print the aggregate metrics."""
    total = metrics.get("total_tickets", 0)
    if total == 0:
        print("\nNo tickets processed.")
        return

    print(f"\n{'='*60}")
    print(f"PROCESSING COMPLETE")
    print(f"{'='*60}")
    print(f"Total tickets:      {total}")
    print(f"Processing time:    {metrics['processing_time_seconds']}s")
    print(f"Throughput:         {metrics['tickets_per_second']} tickets/s")
    print(f"")
    print(f"Status distribution:")
    for status, count in metrics.get("status_distribution", {}).items():
        pct = count / total * 100
        print(f"  {status:<12} {count:>4} ({pct:.1f}%)")
    print(f"")
    print(f"Request type distribution:")
    for rtype, count in metrics.get("request_type_distribution", {}).items():
        pct = count / total * 100
        print(f"  {rtype:<16} {count:>4} ({pct:.1f}%)")
    print(f"")
    print(f"Pipeline actions:")
    print(f"  Safety blocks:              {metrics['safety_blocks']}")
    print(f"  Low-confidence escalations: {metrics['low_confidence_escalations']}")
    print(f"  LLM calls:                  {metrics['llm_calls']}")
    print(f"  LLM successful:             {metrics['llm_successes']}")
    print(f"  LLM failed (after retries): {metrics['llm_failures']}")
    print(f"  API errors:                 {api_errors}")
    print(f"")
    print(f"Retrieval stats:")
    print(f"  Avg chunks retrieved:       {metrics['average_chunks_retrieved']}")
    print(f"  Avg top BM25 score:         {metrics['average_top_bm25_score']}")


def main():
    args = parse_args()

    # ── load env ──────────────────────────────────────────────────────────
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("[main] ERROR: OPENAI_API_KEY not set. Copy .env.example → .env and add your key.")
        sys.exit(1)

    client = OpenAI(api_key=api_key)

    # ── build index ───────────────────────────────────────────────────────
    index = build_index(force=args.rebuild_index)

    # ── load tickets ──────────────────────────────────────────────────────
    tickets = load_tickets(args.tickets, dry_run=args.dry_run)
    print(f"[main] Loaded {len(tickets)} tickets from {args.tickets}")

    # ── process ───────────────────────────────────────────────────────────
    start_time = time.time()
    results = []
    all_metrics = []
    api_errors = 0

    for i, ticket in enumerate(tqdm(tickets, desc="Triaging tickets")):
        print(f"\n[{i+1}/{len(tickets)}] Company={ticket['company']} | "
              f"Subject={ticket['subject'][:60]}")

        try:
            result = process_ticket(
                issue=ticket["issue"],
                subject=ticket["subject"],
                company=ticket["company"],
                index=index,
                client=client,
            )
        except Exception as e:
            print(f"  [main] Unexpected error on ticket {i+1}: {e}")
            api_errors += 1
            result = {
                "status":        "escalated",
                "product_area":  "general",
                "request_type":  "product_issue",
                "response":      "We encountered an unexpected error. A support agent will follow up shortly.",
                "justification": f"Unhandled exception in pipeline: {str(e)[:100]}",
                "_metrics": {
                    "safety_short_circuit": False,
                    "escalated_on_confidence": False,
                    "llm_called": False,
                    "llm_succeeded": False,
                    "chunks_retrieved": 0,
                    "top_bm25_score": 0.0,
                },
            }

        # ── Collect metrics before stripping ──────────────────────────────
        m = result.get("_metrics", {
            "safety_short_circuit": False,
            "escalated_on_confidence": False,
            "llm_called": False,
            "llm_succeeded": False,
            "chunks_retrieved": 0,
            "top_bm25_score": 0.0,
        })
        all_metrics.append(m)

        # Show detailed metrics if verbose
        if args.verbose:
            print(f"  [metrics] safety_block={m.get('safety_short_circuit')} | "
                  f"bm25_score={m.get('top_bm25_score', 0):.2f} | "
                  f"chunks={m.get('chunks_retrieved', 0)} | "
                  f"llm_called={m.get('llm_called')} | "
                  f"llm_ok={m.get('llm_succeeded')}")

        # Strip internal _metrics from output rows
        output_row = {
            "issue":         ticket["issue"],
            "subject":       ticket["subject"],
            "company":       ticket["company"],
            "response":      result.get("response", ""),
            "product_area":  result.get("product_area", "general"),
            "status":        result.get("status", "escalated"),
            "request_type":  result.get("request_type", "product_issue"),
            "justification": result.get("justification", ""),
        }
        results.append(output_row)

        print(f"  → status={output_row['status']} | "
              f"type={output_row['request_type']} | "
              f"area={output_row['product_area']}")

    processing_time = time.time() - start_time

    # ── write output ──────────────────────────────────────────────────────
    write_output(results, args.output)

    # ── compute and display metrics ───────────────────────────────────────
    metrics = compute_metrics(results, processing_time, all_metrics, api_errors)
    print_metrics(metrics, api_errors)

    # Write metrics to JSON for later analysis
    with open(args.metrics, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[main] Metrics written to {args.metrics}")
    print(f"[main] Done. {len(results)} tickets processed.")


if __name__ == "__main__":
    main()