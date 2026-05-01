# Support Triage Agent

A terminal-based AI agent that triages support tickets across **HackerRank**, **Claude**, and **Visa** using only the provided corpus.

---

## Setup

### 1. Install dependencies

```bash
cd code/
pip install -r requirements.txt
```

### 2. Set your OpenAI API key

```bash
cp ../.env.example .env
# edit .env and set OPENAI_API_KEY=sk-...
```

### 3. Run the agent

```bash
python main.py
```

This will:
1. Build the BM25 index from `data/` (first run ~10s, then cached to `.index_cache.pkl`)
2. Process every row in `support_tickets/support_tickets.csv`
3. Write results to `support_tickets/output.csv`

### Optional flags

```bash
# Force rebuild the BM25 index from scratch
python main.py --rebuild-index

# Use a custom input/output path
python main.py --tickets path/to/tickets.csv --output path/to/output.csv
```

---

## Output schema

| Column | Values |
|---|---|
| `status` | `replied` or `escalated` |
| `product_area` | support category from the taxonomy (see `prompts.py`) |
| `request_type` | `product_issue` / `feature_request` / `bug` / `invalid` |
| `response` | user-facing answer grounded in corpus |
| `justification` | internal explanation of the routing decision |

---

## Reproducibility

All results are fully deterministic:

- **LLM sampling**: `temperature=0.0` on every `gpt-4.1-mini` call — no randomness.
- **BM25 index**: built once, cached to `.index_cache.pkl`. Identical corpus → identical index. Rebuild with `--rebuild-index`.
- **Pinned dependencies**: all packages in `requirements.txt` use `>=` lower bounds; pin to exact versions for strict reproducibility (`pip freeze > requirements.lock`).
- **Tested on**: Python 3.11, macOS 14 / Ubuntu 22.04.

> Note: `.index_cache.pkl` is auto-generated and excluded from version control via `.gitignore`.

---

## Design decisions

### BM25 over vector embeddings
With ~700 markdown files and only 25 tickets to process, BM25 (via `rank_bm25`) gives deterministic, fast retrieval with zero embedding API cost. For a corpus this size the keyword matching quality is sufficient.

### Multi-query retrieval for multi-part tickets
The problem statement notes that a single ticket may contain multiple requests. To handle this, `pipeline.py` splits the issue into sentence-level sub-queries (via `nltk`), runs up to 2 BM25 queries, and deduplicates the merged chunk list before passing to the LLM. This ensures all parts of a compound ticket are covered by the retrieved context.

### BM25 confidence gating
If the top BM25 score falls below `BM25_CONFIDENCE_THRESHOLD = 1.5`, the ticket is escalated immediately without an LLM call. This prevents the model from hallucinating answers when no relevant corpus chunk exists.

### Single LLM call per ticket
Rather than chaining classifier → router → responder, everything is handled in one `gpt-4.1-mini` call with a structured system prompt. This minimises latency, cost, and failure surface.

### Escalated vs. replied response consistency
The prompt and `_validate_and_fix()` both enforce a hard rule: if `status=escalated`, the `response` field must only be the standard hand-off message. This prevents the common LLM failure mode of escalating a ticket while simultaneously answering it.

### Fixed product_area taxonomy
`product_area` is constrained to a canonical list defined in `prompts.py` (matching the corpus folder structure). This makes scoring deterministic and prevents free-form strings like `"billing"` vs `"subscriptions-and-billing"` appearing across rows.

### Safety pre-filter (no API cost)
Obvious invalid cases (malicious commands, prompt injection, pure greetings, clearly OOD topics) are caught by regex rules before any API call. This keeps the corpus-grounded LLM call focused on genuine support cases.

### Hard escalation rules in the prompt
The system prompt lists explicit escalation triggers (fraud, billing disputes, score changes, outages, security reports) so the model never tries to answer high-risk tickets from the corpus alone.

### Determinism
`temperature=0.0` is set on all LLM calls. The BM25 index is deterministic once built. Results are fully reproducible.

---

## Requirements

```
openai>=1.30.0
rank_bm25>=0.2.2
pandas>=2.0.0
python-dotenv>=1.0.0
tqdm>=4.66.0
numpy>=1.26.0
nltk>=3.8.0
```