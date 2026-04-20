"""
ingestion.py — Chunk, embed, and index documents.

Chunking Strategy:
- Chunk size: 400 tokens (~1600 chars) with 80-token (320 char) overlap
- Rationale: AI regulation documents have dense, self-contained paragraphs.
  400 tokens captures a full policy concept without losing context. 80-token 
  overlap ensures that topic boundaries straddling chunk edges are preserved
  in at least one chunk. Larger chunks (800+) blur retrieval precision;
  smaller chunks (<200) fragment legal/policy reasoning.
- Split on paragraph boundaries first, then on size if needed.
- Metadata retained: source document, chunk index, char offset.
"""

import os
import json
import re
import math
from pathlib import Path


DATA_DIR = Path(__file__).parent.parent / "data"
INDEX_PATH = Path(__file__).parent.parent / "index.json"

CHUNK_SIZE = 1600       # characters (~400 tokens at ~4 chars/token)
CHUNK_OVERLAP = 320     # characters (~80 tokens)


def load_documents(data_dir: Path) -> list[dict]:
    """Load all .txt files from data_dir."""
    docs = []
    for path in sorted(data_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        docs.append({"source": path.name, "text": text})
    print(f"[Ingestion] Loaded {len(docs)} documents.")
    return docs


def split_into_chunks(doc: dict) -> list[dict]:
    """
    Split a document into overlapping chunks.
    Strategy: prefer paragraph breaks; fall back to sliding window.
    """
    text = doc["text"]
    source = doc["source"]
    
    # Split by double newlines (paragraph boundaries)
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
    
    chunks = []
    current = ""
    current_start = 0
    char_offset = 0

    for para in paragraphs:
        # If adding this paragraph would exceed chunk size, flush current
        if current and len(current) + len(para) + 2 > CHUNK_SIZE:
            chunks.append({
                "source": source,
                "chunk_index": len(chunks),
                "text": current.strip(),
                "char_offset": current_start,
            })
            # Overlap: keep last CHUNK_OVERLAP chars of current as new start
            overlap_text = current[-CHUNK_OVERLAP:] if len(current) > CHUNK_OVERLAP else current
            current = overlap_text + "\n\n" + para
            current_start = char_offset - len(overlap_text)
        else:
            current = (current + "\n\n" + para).strip() if current else para
        char_offset += len(para) + 2

    if current.strip():
        chunks.append({
            "source": source,
            "chunk_index": len(chunks),
            "text": current.strip(),
            "char_offset": current_start,
        })
    
    return chunks


def get_embedding(client, text: str) -> list[float]:
    """
    Use Anthropic's message API to get a pseudo-embedding via a structured
    representation. Since Anthropic doesn't expose a standalone embeddings 
    endpoint in the standard SDK, we use TF-IDF style bag-of-words vectors
    computed locally for retrieval, and use Claude for re-ranking / answering.
    
    For a production system, swap this with OpenAI/Cohere embeddings.
    Here we return a TF-IDF-ready token list (actual vectors computed in VectorStore).
    """
    # Return the text itself; VectorStore will vectorize using TF-IDF
    return text


def build_index(docs: list[dict]) -> dict:
    """Chunk all documents and build an index."""
    all_chunks = []
    for doc in docs:
        chunks = split_into_chunks(doc)
        all_chunks.extend(chunks)
        print(f"[Ingestion]  {doc['source']}: {len(chunks)} chunks")
    
    index = {
        "chunks": all_chunks,
        "total": len(all_chunks),
    }
    print(f"[Ingestion] Total chunks: {len(all_chunks)}")
    return index


def save_index(index: dict, path: Path):
    path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"[Ingestion] Index saved to {path}")


def load_index(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def run_ingestion():
    docs = load_documents(DATA_DIR)
    index = build_index(docs)
    save_index(index, INDEX_PATH)
    return index


if __name__ == "__main__":
    run_ingestion()
