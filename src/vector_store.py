"""
vector_store.py — TF-IDF based vector store for chunk retrieval.

Using TF-IDF (scikit-learn) instead of neural embeddings because:
1. No external embedding API key required (self-contained)
2. Sufficient for this 4-document corpus
3. Transparent and inspectable — satisfies the assignment's "explainable" constraint
4. Fast and deterministic

For production: swap TfidfVectorizer with OpenAI/Cohere embeddings + cosine similarity.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class VectorStore:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.texts = [c["text"] for c in chunks]
        
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),   # unigrams + bigrams for better phrase matching
            max_df=0.95,           # ignore very common terms
            min_df=1,
            sublinear_tf=True,     # apply log normalization to TF
        )
        self.matrix = self.vectorizer.fit_transform(self.texts)
        print(f"[VectorStore] Built TF-IDF matrix: {self.matrix.shape[0]} chunks × {self.matrix.shape[1]} features")

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        """
        Retrieve top_k most relevant chunks for a query.
        Returns list of dicts with chunk data + similarity score.
        """
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix)[0]
        
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            chunk = self.chunks[idx].copy()
            chunk["similarity_score"] = float(scores[idx])
            results.append(chunk)
        
        return results

    def retrieve_with_threshold(self, query: str, top_k: int = 5, threshold: float = 0.05) -> list[dict]:
        """Retrieve chunks above a minimum similarity threshold."""
        results = self.retrieve(query, top_k=top_k)
        return [r for r in results if r["similarity_score"] >= threshold]
