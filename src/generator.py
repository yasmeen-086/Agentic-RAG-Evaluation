"""
generator.py — Answer generation using Groq API (llama3-70b).

Generates grounded answers from retrieved chunks.
Different prompts for FACTUAL vs SYNTHESIS vs OUT_OF_SCOPE.
Handles contradictions across documents explicitly.
"""

from groq import Groq
from src.router import QueryType, RoutingDecision


def _format_chunks(chunks: list[dict]) -> str:
    """Format retrieved chunks as a numbered context block."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(
            f"[Source {i}: {chunk['source']} (chunk #{chunk['chunk_index']}, "
            f"similarity={chunk['similarity_score']:.3f})]\n{chunk['text']}"
        )
    return "\n\n---\n\n".join(parts)


FACTUAL_SYSTEM = """You are a precise AI regulation analyst. Answer questions using ONLY the provided source chunks.

Rules:
- Base your answer strictly on the provided chunks. Do NOT add information from outside.
- If a specific number, date, or fact is requested, quote it directly from the source.
- If the chunks contain contradictory information, flag it explicitly: "NOTE: Sources disagree — [explain discrepancy]"
- Keep the answer focused and cite which source you're drawing from.
- If the chunks don't contain enough info, say: "The provided documents do not contain sufficient information to answer this."
"""

SYNTHESIS_SYSTEM = """You are a thorough AI regulation analyst. Synthesize information across multiple source documents to answer the question.

Rules:
- Combine information from ALL relevant provided chunks.
- Organize your answer clearly (e.g., by jurisdiction, by theme, or chronologically).
- If sources contradict each other, explicitly flag it: "NOTE: Sources disagree — [explain]"
- Attribute claims to their source document.
- Do NOT hallucinate or add external knowledge.
"""

OUT_OF_SCOPE_RESPONSE = """I cannot answer this question from the available documents.

The four documents in this knowledge base cover: EU AI Act provisions and implementation, US Executive Order on AI (October 2023), China's AI regulations (generative AI, deepfakes, recommendation algorithms), UK AI regulation approach, compliance requirements, risk classifications, penalties, and technical documentation standards.

Your question falls outside these topics. Please rephrase or ask about AI regulation content covered in the documents."""


def generate_answer(
    client: Groq,
    query: str,
    routing: RoutingDecision,
    retrieved_chunks: list[dict],
    model: str = "llama-3.3-70b-versatile",
) -> dict:
    """
    Generate an answer based on query type.
    Returns dict with answer text and metadata.
    """

    if routing.query_type == QueryType.OUT_OF_SCOPE:
        return {
            "answer": OUT_OF_SCOPE_RESPONSE,
            "query_type": QueryType.OUT_OF_SCOPE,
            "chunks_used": 0,
            "model": None,
        }

    # Filter to only meaningfully relevant chunks
    relevant_chunks = [c for c in retrieved_chunks if c["similarity_score"] > 0.04]
    if not relevant_chunks:
        return {
            "answer": "The provided documents do not contain sufficient information to answer this question.",
            "query_type": routing.query_type,
            "chunks_used": 0,
            "model": model,
        }

    context = _format_chunks(relevant_chunks)

    if routing.query_type == QueryType.FACTUAL:
        system_prompt = FACTUAL_SYSTEM
        user_message = f"""Question: {query}

Source Documents:
{context}

Provide a direct, factual answer based strictly on the sources above."""

    else:  # SYNTHESIS
        system_prompt = SYNTHESIS_SYSTEM
        user_message = f"""Question: {query}

Source Documents:
{context}

Synthesize information from the sources above to provide a comprehensive answer."""

    response = client.chat.completions.create(
        model=model,
        max_tokens=1000,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )

    answer_text = response.choices[0].message.content

    return {
        "answer": answer_text,
        "query_type": routing.query_type,
        "chunks_used": len(relevant_chunks),
        "model": model,
        "sources_cited": list(set(c["source"] for c in relevant_chunks)),
    }