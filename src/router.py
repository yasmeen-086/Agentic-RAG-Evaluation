"""
router.py — Agentic Query Router.

Routes each query into one of three types using EXPLICIT, INSPECTABLE logic:
  - FACTUAL:    Answer exists directly in a single chunk
  - SYNTHESIS:  Answer requires combining info from multiple chunks/docs
  - OUT_OF_SCOPE: Documents don't contain enough info to answer

Routing is a two-stage pipeline:
  Stage 1: Keyword + structural heuristics (fast, deterministic)
  Stage 2: Retrieval confidence check (similarity scores of top chunks)

This is NOT a black-box LLM router — every decision is logged and explainable.
"""

import re
from dataclasses import dataclass
from enum import Enum


class QueryType(str, Enum):
    FACTUAL = "FACTUAL"
    SYNTHESIS = "SYNTHESIS"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"


@dataclass
class RoutingDecision:
    query_type: QueryType
    confidence: float          # 0.0 - 1.0
    reasoning: str             # human-readable explanation
    top_scores: list[float]    # similarity scores of top retrieved chunks
    retrieved_sources: list[str]  # which docs were hit


# --- Stage 1: Heuristic signals ---

SYNTHESIS_PATTERNS = [
    r"\bcompare\b", r"\bcomparison\b", r"\bdifference(s)?\b", r"\bsimilarit(y|ies)\b",
    r"\bacross (countries|jurisdictions|regions|all)\b",
    r"\ball (three|major|jurisdictions)\b",
    r"\bboth\b.*(us|eu|china|uk)",
    r"\bconverge\b", r"\bdiverge\b", r"\bagree\b", r"\bdisagree\b",
    r"\boverall\b", r"\bin general\b", r"\bsummariz(e|ing)\b",
    r"\bwhat do .* (have in common|share)\b",
    r"\bhow (do|does) .* differ\b",
    r"\bcommon theme(s)?\b", r"\bshared (theme|pattern|approach|feature)(s)?\b",
    r"\bhow is .* different\b",
    r"\bversus\b",
    r"\bmentioned across\b", r"\bacross (the )?documents?\b",
    r"\breliab(le|ility)\b",
]

# Specific-fact patterns: queries asking for a single number, date, or definition
SPECIFIC_FACT_PATTERNS = [
    r"\bwhen (did|was|were)\b",
    r"\bwhat (year|date|month)\b",
    r"\bwhat (is the|are the) (maximum|minimum|threshold|limit|deadline)\b",
    r"\bwhat (is the|are the) (definition|definition of)\b",
    r"\bwhich .*(category|tier|level|class)\b",
    r"\bhow (much|many)\b",
    r"\bwhat computational\b",
    r"\bwhat percentage\b",
    r"\bwhat fine\b",
]

OUT_OF_SCOPE_SIGNALS = [
    r"\bstock price\b", r"\bshare price\b", r"\bmarket cap\b",
    r"\bwho (founded|invented|created) (openai|google|microsoft|anthropic)\b",
    r"\bwhen was (openai|google|microsoft|anthropic) (founded|created)\b",
    r"\bsalary\b", r"\bjob openings?\b", r"\bhiring\b",
    r"\blatest model\b", r"\bgpt-[45]\b", r"\bclaude [23]\b",
    r"\bweather\b", r"\bsports\b", r"\brecipe\b",
    r"\bpolitics\b(?!.*ai)", r"\belection\b(?!.*ai)",
    r"\bgdp\b", r"\bgross domestic product\b",
    r"\btrain(ing)? (a )?(large language model|llm|neural network)\b",
    r"\bbest practice(s)? for (training|fine.?tuning|building)\b",
    r"\bbenchmark (performance|score|result)\b",
    r"\b(gpt|claude|gemini|llama).*(vs|versus|compare).*(gpt|claude|gemini|llama)\b",
]

# Topics clearly covered in the documents
IN_SCOPE_SIGNALS = [
    r"\beu ai act\b", r"\bartificial intelligence act\b",
    r"\bexecutive order\b", r"\bbiden\b",
    r"\bchina\b.*(ai|regulation|generative)",
    r"\buk\b.*(ai|regulation)",
    r"\bhigh.?risk\b", r"\bconformity assessment\b",
    r"\bpenalt(y|ies)\b", r"\bfine(s)?\b",
    r"\btransparency\b", r"\bwatermark\b",
    r"\bfrontier model\b",
    r"\brisk classif\b", r"\brisk categor\b",
    r"\bopen source\b", r"\bgdpr\b",
    r"\bcompliance\b", r"\bregulat\b",
    r"\bbiometric\b", r"\bdeepfake\b",
    r"\btechnical documentation\b",
    r"\bdata (requirement|governance|training)\b",
    r"\bflop\b", r"\bfloating point\b",
]


def _matches_any(text: str, patterns: list[str]) -> bool:
    text_lower = text.lower()
    return any(re.search(p, text_lower) for p in patterns)


def _count_matches(text: str, patterns: list[str]) -> int:
    text_lower = text.lower()
    return sum(1 for p in patterns if re.search(p, text_lower))


def route_query(query: str, retrieved_chunks: list[dict]) -> RoutingDecision:
    """
    Determine query type using explicit heuristic + retrieval confidence pipeline.
    
    Decision logic (fully inspectable):
    1. If no retrieved chunks have score > 0.05 AND no in-scope signals → OUT_OF_SCOPE
    2. If synthesis patterns found AND multiple docs retrieved → SYNTHESIS  
    3. If top score is high (>0.20) and top chunk is clearly sufficient → FACTUAL
    4. Otherwise → SYNTHESIS (conservative: better to synthesize than miss info)
    """
    query_lower = query.lower()
    
    top_scores = [c["similarity_score"] for c in retrieved_chunks]
    sources = list(set(c["source"] for c in retrieved_chunks if c["similarity_score"] > 0.05))
    max_score = max(top_scores) if top_scores else 0.0
    high_score_chunks = [c for c in retrieved_chunks if c["similarity_score"] > 0.10]
    high_score_sources = list(set(c["source"] for c in high_score_chunks))
    
    # --- OUT_OF_SCOPE check ---
    has_out_of_scope_signal = _matches_any(query, OUT_OF_SCOPE_SIGNALS)
    has_in_scope_signal = _matches_any(query, IN_SCOPE_SIGNALS)
    
    # Out-of-scope wins if: explicit OOS signal present AND either no in-scope OR max score is low
    if has_out_of_scope_signal and (not has_in_scope_signal or max_score < 0.12):
        return RoutingDecision(
            query_type=QueryType.OUT_OF_SCOPE,
            confidence=0.90,
            reasoning="Query matches out-of-scope keyword patterns (GDP, stock price, LLM training, benchmark comparison, founding history) not covered in the AI regulation documents.",
            top_scores=top_scores,
            retrieved_sources=sources,
        )
    
    if max_score < 0.05 and not has_in_scope_signal:
        return RoutingDecision(
            query_type=QueryType.OUT_OF_SCOPE,
            confidence=0.80,
            reasoning=f"Low retrieval confidence (max score={max_score:.3f}) and no in-scope keyword signals found. Query topic likely not covered in documents.",
            top_scores=top_scores,
            retrieved_sources=sources,
        )
    
    # --- SYNTHESIS check ---
    has_synthesis_pattern = _matches_any(query, SYNTHESIS_PATTERNS)
    has_specific_fact_pattern = _matches_any(query, SPECIFIC_FACT_PATTERNS)
    spans_multiple_docs = len(high_score_sources) >= 2
    
    # Specific-fact queries (date, year, threshold, which category) should go FACTUAL
    # even if chunks span multiple docs — we just want the direct answer
    if has_specific_fact_pattern and not has_synthesis_pattern:
        if max_score >= 0.10:
            return RoutingDecision(
                query_type=QueryType.FACTUAL,
                confidence=min(0.92, 0.65 + max_score),
                reasoning=f"Query asks for a specific fact (date/number/threshold/category). Top score={max_score:.3f}. Routing to FACTUAL for direct answer.",
                top_scores=top_scores,
                retrieved_sources=sources,
            )

    if has_synthesis_pattern or spans_multiple_docs:
        reason_parts = []
        if has_synthesis_pattern:
            reason_parts.append("query contains synthesis-indicating language (compare/difference/across/overall)")
        if spans_multiple_docs:
            reason_parts.append(f"relevant chunks found across {len(high_score_sources)} different documents: {high_score_sources}")
        
        return RoutingDecision(
            query_type=QueryType.SYNTHESIS,
            confidence=0.85 if (has_synthesis_pattern and spans_multiple_docs) else 0.70,
            reasoning="; ".join(reason_parts),
            top_scores=top_scores,
            retrieved_sources=sources,
        )
    
    # --- FACTUAL check ---
    if max_score >= 0.12 and len(high_score_chunks) >= 1:
        return RoutingDecision(
            query_type=QueryType.FACTUAL,
            confidence=min(0.95, 0.60 + max_score),
            reasoning=f"High retrieval confidence (max score={max_score:.3f}) with relevant chunks concentrated in a single source. Answer likely contained in top chunk(s).",
            top_scores=top_scores,
            retrieved_sources=sources,
        )
    
    # --- Default: conservative SYNTHESIS ---
    return RoutingDecision(
        query_type=QueryType.SYNTHESIS,
        confidence=0.55,
        reasoning=f"Moderate retrieval scores (max={max_score:.3f}), no clear single-source answer; defaulting to synthesis to avoid missing relevant context.",
        top_scores=top_scores,
        retrieved_sources=sources,
    )
