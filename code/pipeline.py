"""
pipeline.py
Core processing pipeline.
For each ticket: safety check → BM25 retrieval → single GPT-4.1-mini call → parsed output.
Enhanced with:
- Unicode normalization for safety
- Cross-domain detection
- Better logging and error distinction
- Metrics collection
"""

import json
import time
import re
import unicodedata
import nltk
from typing import Dict, List, Optional, Tuple

from openai import OpenAI

from safety import check as safety_check
from retriever import retrieve, format_chunks_for_prompt
from prompts import SYSTEM_PROMPT, build_user_prompt

# ── constants ──────────────────────────────────────────────────────────────
MODEL = "gpt-4.1-mini"
MAX_RETRIES = 3
RETRY_DELAY = 2   # seconds

# Minimum BM25 score for the top chunk to be considered "confident" retrieval.
# Below this threshold we escalate rather than risk a hallucinated answer.
BM25_CONFIDENCE_THRESHOLD = 1.5

VALID_STATUSES = {"replied", "escalated"}
VALID_REQUEST_TYPES = {"product_issue", "feature_request", "bug", "invalid"}

# ── fallback result ────────────────────────────────────────────────────────
FALLBACK_RESULT = {
    "status":        "escalated",
    "product_area":  "general",
    "request_type":  "product_issue",
    "response":      "We were unable to process your request automatically. A support agent will follow up with you shortly.",
    "justification": "Pipeline error: could not parse model output. Defaulting to escalation for safety.",
}

# Escalated tickets should not self-answer — use this template for the
# user-facing response whenever status=escalated.
ESCALATED_RESPONSE_TEMPLATE = (
    "Thank you for reaching out. Your request has been escalated to our support team "
    "and a representative will follow up with you shortly."
)


def _normalize_text(text: str) -> str:
    """Normalize Unicode for consistent processing."""
    text = unicodedata.normalize('NFKC', text)
    text = re.sub(r'[\u200b\u200c\u200d\u200e\u200f\ufeff]', '', text)
    return text


def _clean_json(raw: str) -> str:
    """Strip markdown code fences if the model wrapped output in them."""
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    return raw.strip()


def _validate_and_fix(result: Dict) -> Dict:
    """Ensure all required keys exist and values are within allowed sets."""
    result.setdefault("status", "escalated")
    result.setdefault("product_area", "general")
    result.setdefault("request_type", "product_issue")
    result.setdefault("response", "Please contact support for further assistance.")
    result.setdefault("justification", "No justification provided.")

    if result["status"] not in VALID_STATUSES:
        result["status"] = "escalated"
    if result["request_type"] not in VALID_REQUEST_TYPES:
        result["request_type"] = "product_issue"

    # Fix inconsistency: escalated tickets must NOT contain a self-serve answer.
    if result["status"] == "escalated":
        result["response"] = ESCALATED_RESPONSE_TEMPLATE

    return result


def _call_llm(client: OpenAI, user_prompt: str) -> Optional[Dict]:
    """Call the LLM with retries. Returns parsed JSON dict or None on failure."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": user_prompt},
                ],
                temperature=0.0,       # deterministic
                max_tokens=1200,
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content
            cleaned = _clean_json(raw)
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            print(f"  [pipeline] JSON parse error (attempt {attempt}): {e}")
            # Log the raw output for debugging
            print(f"  [pipeline] Raw model output: {raw[:200]}...")
        except Exception as e:
            print(f"  [pipeline] API error (attempt {attempt}): {e}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY * attempt)

    return None


def _split_into_sub_queries(issue: str, subject: str) -> List[str]:
    """
    For multi-part tickets, produce up to 2 distinct query strings so BM25
    can retrieve chunks relevant to each part of the request.
    
    Strategy: split on sentence boundaries, keep the subject + each sentence
    as a separate query, deduplicate, and cap at 2.
    """
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)

    sentences = nltk.sent_tokenize(issue.strip())
    queries = []
    for sent in sentences:
        q = f"{subject} {sent}".strip()
        if q not in queries:
            queries.append(q)
        if len(queries) == 2:
            break

    # Always fall back to the full combined query
    full = f"{subject} {issue}".strip()
    if full not in queries:
        queries.insert(0, full)

    return queries[:2]


def _multi_retrieve(
    issue: str, 
    subject: str, 
    company: Optional[str], 
    index: Dict
) -> Tuple[List[Dict], float, int]:
    """
    Run up to 2 BM25 queries and merge results (deduplicated by file_path).
    Returns (chunks, top_score, num_chunks_before_dedup).
    """
    queries = _split_into_sub_queries(issue, subject)
    seen_files = set()
    merged: List[Dict] = []
    top_score = 0.0
    total_retrieved = 0

    for q in queries:
        chunks = retrieve(q, company=company, index=index, top_k=5)
        total_retrieved += len(chunks)
        for chunk in chunks:
            if chunk["file_path"] not in seen_files:
                seen_files.add(chunk["file_path"])
                merged.append(chunk)
            if chunk["score"] > top_score:
                top_score = chunk["score"]

    # Keep top 5 after merge
    merged = merged[:5]
    return merged, top_score, total_retrieved


def process_ticket(
    issue: str,
    subject: str,
    company: str,
    index: Dict,
    client: OpenAI,
) -> Dict:
    """
    Full pipeline for a single ticket.
    Returns a result dict with keys:
        status, product_area, request_type, response, justification
    
    Also returns a `_metrics` dict for internal tracking (populated but not
    included in final output).
    """
    metrics = {
        "safety_short_circuit": False,
        "chunks_retrieved": 0,
        "top_bm25_score": 0.0,
        "escalated_on_confidence": False,
        "llm_called": False,
        "llm_succeeded": False,
        "parse_failures": 0,
    }

    # ── Normalize inputs ──────────────────────────────────────────────────
    issue = _normalize_text(issue)
    subject = _normalize_text(subject)

    # ── 1. Safety pre-filter ──────────────────────────────────────────────
    safety_result = safety_check(issue, subject, company)
    if safety_result:
        print("  [pipeline] Short-circuited by safety layer.")
        metrics["safety_short_circuit"] = True
        safety_result["_metrics"] = metrics
        return safety_result

    # ── 2. Multi-query BM25 retrieval ─────────────────────────────────────
    company_hint = company if company and company.lower() != "none" else None
    chunks, top_score, total_retrieved = _multi_retrieve(issue, subject, company_hint, index)

    metrics["chunks_retrieved"] = total_retrieved
    metrics["top_bm25_score"] = top_score

    print(f"  [pipeline] BM25 top score: {top_score:.3f} | "
          f"chunks retrieved: {total_retrieved} | after dedup: {len(chunks)}")

    # ── 2a. Low-confidence retrieval → escalate immediately ───────────────
    if top_score < BM25_CONFIDENCE_THRESHOLD:
        metrics["escalated_on_confidence"] = True
        
        if len(chunks) == 0:
            justification = (
                "No corpus chunks were retrieved for this query. "
                "This may indicate either a novel topic not covered in the corpus, "
                "or an indexing gap. Escalating to avoid hallucination."
            )
        else:
            justification = (
                f"Retrieval confidence too low (top BM25 score: {top_score:.2f}). "
                "No sufficiently relevant corpus excerpt found — escalating to avoid hallucination."
            )
        
        print("  [pipeline] Low BM25 confidence — escalating without LLM call.")
        result = {
            "status":        "escalated",
            "product_area":  "general",
            "request_type":  "product_issue",
            "response":      ESCALATED_RESPONSE_TEMPLATE,
            "justification": justification,
            "_metrics":      metrics,
        }
        return result

    corpus_text = format_chunks_for_prompt(chunks)

    # Infer product_area from top retrieved chunk as fallback
    inferred_area = chunks[0]["product_area"] if chunks else "general"

    # ── 3. LLM call ───────────────────────────────────────────────────────
    metrics["llm_called"] = True
    user_prompt = build_user_prompt(issue, subject, company, corpus_text)
    raw_result = _call_llm(client, user_prompt)

    if raw_result is None:
        metrics["llm_succeeded"] = False
        result = dict(FALLBACK_RESULT)
        result["product_area"] = inferred_area
        result["_metrics"] = metrics
        return result

    metrics["llm_succeeded"] = True
    result = _validate_and_fix(raw_result)

    # If model left product_area blank or defaulted to general, use BM25-inferred value
    if not result.get("product_area") or result["product_area"] == "general":
        result["product_area"] = inferred_area

    result["_metrics"] = metrics
    return result