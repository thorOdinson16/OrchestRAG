"""
indexer.py
Walks the data/ corpus, parses every .md file, chunks the text,
and builds a BM25 index. Cached to disk so it only runs once.
Now with stemming for better token matching.
"""

import os
import re
import pickle
import string
from pathlib import Path
from typing import List, Dict

from rank_bm25 import BM25Okapi
from nltk.stem import PorterStemmer

# ── paths ──────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent.parent          # repo root
DATA_DIR = ROOT_DIR / "data"
CACHE_PATH = Path(__file__).parent / ".index_cache.pkl"

CHUNK_SIZE = 400      # approximate words per chunk
CHUNK_OVERLAP = 50    # word overlap between consecutive chunks

# ── stemming ───────────────────────────────────────────────────────────────
_stemmer = PorterStemmer()

# ── company detection from folder path ────────────────────────────────────
COMPANY_MAP = {
    "hackerrank": "HackerRank",
    "claude":     "Claude",
    "visa":       "Visa",
}


def detect_company(path: Path) -> str:
    parts = [p.lower() for p in path.parts]
    for key, name in COMPANY_MAP.items():
        if key in parts:
            return name
    return "Unknown"


def detect_product_area(path: Path) -> str:
    """
    Infer product_area from the folder hierarchy.
    Uses the most specific subfolder name under the company folder.
    """
    parts = list(path.parts)
    lower_parts = [p.lower() for p in parts]
    for key in COMPANY_MAP:
        if key in lower_parts:
            idx = lower_parts.index(key)
            candidates = parts[idx + 1: -1]   # exclude filename
            if candidates:
                area = candidates[-1]
                area = re.sub(r"%[0-9A-Fa-f]{2}", "-", area)
                area = area.replace("_", "-")
                return area
    return "general"


# ── markdown parsing ───────────────────────────────────────────────────────
FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def parse_md(file_path: Path) -> Dict:
    raw = file_path.read_text(encoding="utf-8", errors="ignore")

    # strip frontmatter
    meta = {}
    m = FRONTMATTER_RE.match(raw)
    if m:
        fm = m.group(1)
        raw = raw[m.end():]
        for line in fm.splitlines():
            if ":" in line:
                k, _, v = line.partition(":")
                meta[k.strip()] = v.strip().strip('"')

    title = meta.get("title", file_path.stem.replace("-", " "))
    source_url = meta.get("source_url", "")

    # strip markdown syntax for cleaner BM25 tokens
    text = re.sub(r"#+\s*", "", raw)           # headings
    text = re.sub(r"\*{1,2}(.+?)\*{1,2}", r"\1", text)  # bold/italic
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # links
    text = re.sub(r"`{1,3}[^`]*`{1,3}", " ", text)        # code
    text = re.sub(r"\s+", " ", text).strip()

    return {
        "title": title,
        "source_url": source_url,
        "text": text,
        "file_path": str(file_path),
    }


# ── chunking ───────────────────────────────────────────────────────────────
def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    words = text.split()
    if len(words) <= size:
        return [text]
    chunks = []
    start = 0
    while start < len(words):
        end = start + size
        chunks.append(" ".join(words[start:end]))
        start += size - overlap
    return chunks


# ── tokeniser (now with stemming) ─────────────────────────────────────────
def tokenise(text: str) -> List[str]:
    """Lowercase, remove punctuation, and apply Porter stemming."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    return [_stemmer.stem(token) for token in tokens]


# ── main build ─────────────────────────────────────────────────────────────
def build_index(force: bool = False) -> Dict:
    if not force and CACHE_PATH.exists():
        with open(CACHE_PATH, "rb") as f:
            print("[indexer] Loaded index from cache.")
            return pickle.load(f)

    print("[indexer] Building index from corpus …")
    docs = []   # list of chunk metadata dicts

    md_files = list(DATA_DIR.rglob("*.md"))
    print(f"[indexer] Found {len(md_files)} markdown files.")

    for md_file in md_files:
        parsed = parse_md(md_file)
        company = detect_company(md_file)
        product_area = detect_product_area(md_file)

        for chunk in chunk_text(parsed["text"]):
            docs.append({
                "company":      company,
                "product_area": product_area,
                "title":        parsed["title"],
                "source_url":   parsed["source_url"],
                "file_path":    parsed["file_path"],
                "text":         chunk,
            })

    tokenised = [tokenise(d["text"] + " " + d["title"]) for d in docs]
    bm25 = BM25Okapi(tokenised)

    index = {"bm25": bm25, "docs": docs}

    with open(CACHE_PATH, "wb") as f:
        pickle.dump(index, f)

    print(f"[indexer] Done. {len(docs)} chunks indexed.")
    return index


if __name__ == "__main__":
    build_index(force=True)