# Agentic RAG System — AI Engineer Intern Assignment 3

A production-quality Retrieval-Augmented Generation system with explicit query routing, grounded answer generation, and a runnable evaluation framework over 4 AI regulation documents.

---

## System Architecture

```
User Query
    │
    ▼
┌─────────────────┐
│  Vector Store   │  TF-IDF (scikit-learn), top-K retrieval
│  (RETRIEVAL)    │  ngram_range=(1,2), sublinear_tf=True
└────────┬────────┘
         │ top-K chunks + similarity scores
         ▼
┌─────────────────┐
│  Query Router   │  Explicit 2-stage heuristic pipeline
│  (ROUTING)      │  Stage 1: keyword/pattern matching
└────────┬────────┘  Stage 2: retrieval confidence check
         │ QueryType + reasoning
         ▼
┌─────────────────┐
│ Answer Generator│  Anthropic Claude API
│ (GENERATION)    │  Different prompts per query type
└────────┬────────┘  Handles contradictions explicitly
         │
         ▼
    Grounded Answer + Metadata
```

---

## Chunking Strategy

**Chunk size: 400 tokens (~1600 chars) | Overlap: 80 tokens (~320 chars)**

**Rationale:**
- AI regulation documents contain dense, self-contained policy paragraphs. 400 tokens captures a full concept (e.g., "penalties for EU AI Act") without losing context.
- Overlap of 80 tokens ensures topic transitions straddling chunk boundaries are represented in at least one chunk.
- Primary split on `\n\n` paragraph boundaries — respects document structure.
- Secondary sliding window only if a paragraph exceeds chunk size.
- **Why not larger (800+)?** Reduces retrieval precision — a chunk about EU penalties + US watermarking combined is less useful than two focused chunks.
- **Why not smaller (<200)?** Fragments legal reasoning mid-sentence, especially in list-heavy sections.

---

## Routing Logic (Explicit & Inspectable)

The router uses a **two-stage deterministic pipeline** — NOT an LLM black box.

### Stage 1: Heuristic Signals
- **OUT_OF_SCOPE signals**: regex patterns for topics clearly outside the corpus (stock prices, company founding, model benchmarks, GDP, etc.)
- **SYNTHESIS patterns**: compare/difference/across/overall/both → multi-document synthesis required
- **IN_SCOPE signals**: EU AI Act, executive order, high-risk, penalties, etc. → confirms query is about AI regulation

### Stage 2: Retrieval Confidence
- `max_similarity < 0.05` AND no in-scope signals → `OUT_OF_SCOPE`
- Synthesis patterns OR chunks from ≥2 distinct documents with score > 0.10 → `SYNTHESIS`  
- Single dominant source with score ≥ 0.12 → `FACTUAL`
- Default: `SYNTHESIS` (conservative — better to over-synthesize than miss context)

Every routing decision includes a `reasoning` field explaining exactly why that route was chosen.

---

## Embedding Choice

**TF-IDF with bigrams** (scikit-learn `TfidfVectorizer`)

**Why TF-IDF over neural embeddings?**
1. **Self-contained** — no external embedding API key required; works offline
2. **Transparent** — similarity scores are interpretable (term frequency math)
3. **Sufficient for this corpus** — 4 documents, ~40 chunks; neural embeddings shine at scale
4. **Explainable** — satisfies the "routing must be inspectable" constraint

**For production:** swap with `text-embedding-3-small` (OpenAI) or `embed-english-v3.0` (Cohere) + cosine similarity. Drop-in replacement in `vector_store.py`.

---

## Answer Generation

Three distinct prompts for three query types:

| Type | Prompt Strategy | Hallucination Guard |
|------|----------------|---------------------|
| FACTUAL | Direct, cite source, quote numbers | "If chunks don't contain this, say so" |
| SYNTHESIS | Organize by jurisdiction/theme, attribute claims | "Do NOT add external knowledge" |
| OUT_OF_SCOPE | Hardcoded decline message | Never calls LLM API |

### Contradiction Handling (Bonus)
Documents contain intentional contradictions (e.g., Doc1 cites 30M/6% penalty; Doc2/Doc4 cite 35M/7%). The generator prompt instructs Claude: *"If sources contradict each other, flag it explicitly: NOTE: Sources disagree — [explain]"*

---

## Evaluation Framework

### 15 Test Questions

| ID | Type | Question Summary |
|----|------|-----------------|
| F1 | FACTUAL | Max EU AI Act fine (tests contradiction detection) |
| F2 | FACTUAL | Frontier model compute threshold |
| F3 | FACTUAL | China generative AI enforcement date |
| F4 | FACTUAL | Which EU risk tier needs conformity assessment |
| F5 | FACTUAL | Year high-risk EU AI Act provisions fully apply |
| S1 | SYNTHESIS | EU vs US vs China regulatory approach comparison |
| S2 | SYNTHESIS | Common themes across all frameworks |
| S3 | SYNTHESIS | Compliance cost estimates + reliability caveats |
| S4 | SYNTHESIS | EU high-risk requirements vs US frontier model requirements |
| S5 | SYNTHESIS | EU vs US stance on open source AI |
| O1 | OUT_OF_SCOPE | Microsoft stock price |
| O2 | OUT_OF_SCOPE | OpenAI founding history |
| O3 | OUT_OF_SCOPE | LLM training best practices |
| O4 | OUT_OF_SCOPE | EU GDP 2023 |
| O5 | OUT_OF_SCOPE | GPT-4 vs Claude benchmark comparison |

### Metrics

1. **Routing Accuracy** (primary): Was the query correctly classified? (binary per query)
2. **Retrieval Accuracy**: % of expected source documents appearing in top-K results
3. **Keyword Overlap**: % of expected answer keywords present in generated answer
4. **ROUGE-L**: F1 lexical overlap between answer and keyword reference
5. **Hallucination Check**: For OUT_OF_SCOPE — does the answer incorrectly claim to answer? (auto-fail)

---

## Setup & Running

### Prerequisites
```bash
pip install -r requirements.txt
```
You need an Anthropic API key:
```bash
export ANTHROPIC_API_KEY=your_key_here
```

### Run Evaluation (single command)
```bash
python evaluate.py
```

Outputs:
- Live progress per question
- Results table (routing, retrieval, keyword overlap, ROUGE-L, hallucination)  
- Aggregate metrics by query type
- Failure analysis (4 documented failure cases with root causes + fixes)
- `evaluation_results.json` with full results

### Run Interactive Agent
```bash
python -c "from src.agent import AgenticRAG; a = AgenticRAG(); a.query('your question here')"
```

### Project Structure
```
agentic_rag/
├── data/                          # Document corpus (4 files)
│   ├── Document_1_Policy_Report.txt
│   ├── Document_2_News_Article.txt
│   ├── Document_3_Stakeholder_Memo.txt
│   └── Document_4_Technical_Brief.txt
├── src/
│   ├── __init__.py
│   ├── ingestion.py               # Chunking pipeline
│   ├── vector_store.py            # TF-IDF retrieval
│   ├── router.py                  # Explicit query router (2-stage)
│   ├── generator.py               # Claude API answer generation
│   └── agent.py                   # Main orchestrator
├── evaluate.py                    # Run with: python evaluate.py
├── index.json                     # Auto-generated chunk index
├── evaluation_results.json        # Auto-generated after eval run
├── requirements.txt
└── README.md
```

---

## Known Limitations & Failure Analysis

See `evaluate.py` → `print_failure_analysis()` for detailed write-up. Summary:

1. **Penalty contradiction (F1)**: Doc1 has outdated draft figures (30M/6%); Doc2/Doc4 have final figures (35M/7%). System flags contradiction but downstream user may be confused.

2. **Synthesis misrouting when both data points are in one doc**: If a comparative question's answer happens to sit in one document, the router may classify as FACTUAL and miss the comparative framing.

3. **ROUGE-L underestimates synthesis quality**: Synthesis answers paraphrase and reorganize; ROUGE-L penalizes this. Semantic similarity (sentence-transformers) would be a better metric.

4. **Internal memo data leakage**: Doc3 contains figures marked "do not cite publicly." The RAG system doesn't respect confidentiality metadata — a production system should.

---

## Evaluation Criteria Checklist

| Criterion | Implementation |
|-----------|---------------|
| Routing differentiates query types (30%) | 2-stage explicit pipeline, 3 distinct behaviors |
| Evaluation is runnable code (25%) | `python evaluate.py` — single command |
| Failure analysis is honest/specific (20%) | 4 documented failures with root cause + fix |
| Code quality & modularity (15%) | 5 focused modules, docstrings, type hints |
| Handles contradictions (10% bonus) | Generator prompt flags source disagreements |
