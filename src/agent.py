"""
agent.py — Main Agentic RAG orchestrator.

Ties together: ingestion → vector store → routing → retrieval → generation
Each step is logged for full transparency/inspectability.
"""

from groq import Groq
from pathlib import Path
from src.ingestion import run_ingestion, load_index, INDEX_PATH
from src.vector_store import VectorStore
from src.router import route_query, RoutingDecision, QueryType
from src.generator import generate_answer


class AgenticRAG:
    def __init__(self, rebuild_index: bool = False):
        self.client = Groq()
        
        # Load or build index
        if rebuild_index or not INDEX_PATH.exists():
            print("[Agent] Building index from documents...")
            index = run_ingestion()
        else:
            print("[Agent] Loading existing index...")
            index = load_index(INDEX_PATH)
        
        self.store = VectorStore(index["chunks"])
        print(f"[Agent] Ready. {index['total']} chunks indexed.\n")

    def query(self, question: str, top_k: int = 6, verbose: bool = True) -> dict:
        """
        Process a query end-to-end:
        1. Retrieve candidate chunks
        2. Route to query type
        3. Generate grounded answer
        
        Returns full result dict for evaluation.
        """
        if verbose:
            print(f"\n{'='*60}")
            print(f"QUERY: {question}")
            print(f"{'='*60}")
        
        # Step 1: Retrieve
        retrieved = self.store.retrieve(question, top_k=top_k)
        
        if verbose:
            print(f"\n[Retrieval] Top {top_k} chunks:")
            for r in retrieved:
                print(f"  [{r['similarity_score']:.3f}] {r['source']} chunk#{r['chunk_index']}")
        
        # Step 2: Route
        routing = route_query(question, retrieved)
        
        if verbose:
            print(f"\n[Router] Type: {routing.query_type.value} | Confidence: {routing.confidence:.2f}")
            print(f"[Router] Reasoning: {routing.reasoning}")
        
        # Step 3: Generate
        result = generate_answer(self.client, question, routing, retrieved)
        
        if verbose:
            print(f"\n[Answer] ({result['query_type'].value}, used {result['chunks_used']} chunks)")
            print(f"\n{result['answer']}")
        
        return {
            "query": question,
            "query_type": routing.query_type.value,
            "routing_confidence": routing.confidence,
            "routing_reasoning": routing.reasoning,
            "top_retrieval_scores": routing.top_scores[:3],
            "retrieved_sources": routing.retrieved_sources,
            "answer": result["answer"],
            "chunks_used": result["chunks_used"],
        }


if __name__ == "__main__":
    agent = AgenticRAG()
    
    # Demo queries
    demo_questions = [
        "What are the penalties for violating the EU AI Act?",
        "How do the EU, US, and China differ in their approaches to AI regulation?",
        "What is the current price of Nvidia stock?",
    ]
    
    for q in demo_questions:
        agent.query(q)
        print()
