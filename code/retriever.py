"""
retriever.py
BM25 search over the indexed corpus.
Returns the top-K most relevant chunks, optionally filtered by company.
Now with company-score boosting for better relevance ranking.
"""

from typing import List, Dict, Optional
import numpy as np

from indexer import tokenise, build_index

TOP_K = 5   # default number of chunks to return per query

# Boost factor applied to BM25 scores for chunks matching the ticket's company.
# This helps surface same-company results without filtering them entirely.
COMPANY_BOOST_FACTOR = 1.2


def retrieve(
    query: str,
    company: Optional[str] = None,
    top_k: int = TOP_K,
    index: Optional[Dict] = None,
) -> List[Dict]:
    """
    Returns top_k chunks most relevant to `query`.
    If `company` is given, results are boosted for matching company
    rather than strictly filtered, allowing cross-company results when relevant.
    
    Each returned dict includes a `score` key and a `file_path` key
    (used by the pipeline for cross-query deduplication).
    """
    if index is None:
        index = build_index()

    bm25 = index["bm25"]
    docs  = index["docs"]

    tokens = tokenise(query)
    scores = bm25.get_scores(tokens)

    # Apply company boost if specified
    if company and company.lower() != "none":
        for i, doc in enumerate(docs):
            if doc["company"].lower() == company.lower():
                scores[i] *= COMPANY_BOOST_FACTOR

    # Ranked indices descending
    ranked = np.argsort(scores)[::-1]

    # Take extra results to allow for dedup
    top_indices = list(ranked[:top_k * 2])

    results = []
    seen_files = set()
    for i in top_indices:
        doc = docs[i]
        # Deduplicate by file so we don't repeat the same article twice
        if doc["file_path"] in seen_files:
            continue
        seen_files.add(doc["file_path"])
        results.append({
            "company":      doc["company"],
            "product_area": doc["product_area"],
            "title":        doc["title"],
            "source_url":   doc["source_url"],
            "file_path":    doc["file_path"],
            "text":         doc["text"][:800],          # cap at 800 chars for prompt economy
            "score":        float(scores[i]),
        })
        if len(results) == top_k:
            break

    return results


def format_chunks_for_prompt(chunks: List[Dict]) -> str:
    """Format retrieved chunks for inclusion in the LLM prompt."""
    if not chunks:
        return "No relevant corpus excerpts were found."
    
    parts = []
    for i, c in enumerate(chunks, 1):
        parts.append(
            f"[Excerpt {i}] Source: {c['title']} "
            f"(Company: {c['company']}, Area: {c['product_area']}, "
            f"Relevance: {c['score']:.2f})\n"
            f"{c['text']}"
        )
    return "\n\n---\n\n".join(parts)


if __name__ == "__main__":
    # Quick smoke test
    idx = build_index()
    results = retrieve("how do I delete my HackerRank account", company="HackerRank", index=idx)
    for r in results:
        print(f"{r['title']} | {r['product_area']} | score={r['score']:.3f}")