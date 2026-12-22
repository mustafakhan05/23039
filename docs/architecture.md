# CEP Agentic Hybrid RAG - System Architecture

## 6-Layer Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                          USER INTERFACE LAYER                       │
│  Streamlit CLI / UI with execution trace viewer                     │
└───────────────────────┬─────────────────────────────────────────────┘
                        │ HTTP/CLI
                        ▼
┌─────────────────────────────────────────────────────────────────────┐
│                  AGENT ORCHESTRATION LAYER (LangGraph)              │
│  State-machine graph with 4 specialized nodes                      │
├───────────────────────┬───────────────────────┬─────────────────────┤
│                       │                       │                   │
│         ▼             ▼                       ▼                   │
│ 1. PLANNER &          2. TOOL-USE &         3. RELEVANCE &       │
│  QUERY DECOMPOSER     RETRIEVAL ROUTER      CONFLICT GRADER       │
│   (Classify +         (Dynamic tool           (Grade chunks for   │
│    Decompose)         selection)          sufficiency +       │
│                     )           temporal validity)      │
│                       │                       │                   │
│        ▼               ▼                       ▼                   │
│        │               │                       │                   │
│ 4. GROUNDED SYNTHESIZER (Generate answer      │
│   with citations + verify claims + abstain) │
└───────────────────────┬───────────────────────┬─────────────────────┘
                        │                       │
                        ▼                       ▼
┌─────────────────────────────────────────────────────────────────────┐
│                  RETRIEVAL & EVIDENCE LAYER                       │
│  ┌─────────────────┐  ┌─────────────────────────┐              │
│  │ Dense Index     │  │ Sparse BM25 Index         │              │
│  │ (FAISS +        │  │ (rank-bm25)               │              │
│  │ embeddings)     │  │                          │              │
│  │ 768/1024-dim    │  │                          │              │
│  └───────┬─────────┘  └───────┬─────────────────┘              │
│          │                     │                          │          │
│   Reciprocal Rank     Cross-Encoder              Metadata│
│   Fusion (RRF)        Reranker (ms-marco-MiniLM-L-6-v2) Filtering│
│          │                     │                          │          │
│        ▼                     ▼                          ▼        ▼    │
│  │ Hybrid Search            │                              │    │
│  │ Router (alpha=0.7)        │                              │    │
│  └───────┬─────────────────┘                              │    │
│          │                                                   │    │
│        ▼                                                   ▼    │
│  │  Retrieved Chunks (reranked top-k)                     │    │
│  └─────────────────────────────────────────────────────────┘    │
└───────────────────────┬─────────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────────────┐
│                  KNOWLEDGE CORPUS LAYER                           │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │ Structure-Aware Ingestion Pipeline                          │   │
│  │  - PDF/HTML/Markdown parsing with layout awareness          │   │
│  │  - Table structure preservation (Markdown/HTML)             │   │
│  │  - Rich metadata per chunk:                               │   │
│  │    • document_id, section_header, effective_date,           │   │
│  │    • authority_level, chunk_index, table_id                │   │
│  │  - Intentional conflict injection: 8-10 document pairs     │   │
│  │    where newer updates revoke/modify older SOPs            │   │
│  └─────────────────────────────────────────────────────────────┘   │
└───────────────────────┬─────────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────────────┐
│                  CONFIGURATION & EVALUATION LAYER                 │
│  .env file (OLLAMA_MODEL, RRF_ALPHA, MAX_ITERATIONS=3)           │
│  Golden Evaluation Dataset (50 Q&A: 15 single-hop, 15 multi-hop, │
│  10 temporal conflict, 10 unanswerable)                          │
│  Ablation Study: Naive RAG vs Hybrid RAG vs Full Agentic Hybrid   │
│  RAG with quantitative metrics                                    │
│  Latency/P95 budgets: < 12s multi-hop, < 4s single-hop           │
│  Token budget: < 4,500 tokens/query average                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Four Specialized Agent Roles

### 1. Planner & Query Decomposer Agent
**Function:** Classifies incoming user queries and decomposes complex questions into atomic sub-queries.

**Query Classifications:**
- **simple_factual**: Single-hop, direct answer from one document/chunk
- **multi_hop_comparative**: Requires synthesizing across 2+ documents/tables
- **temporal_policy_check**: Requires comparing effective dates across documents
- **out_of_scope**: Off-corpus queries, unverifiable claims

**Decomposition Logic:**
- Identify intent entities (drug names, dosages, protocol names, dates)
- Break multi-hop queries into atomic sub-queries
- Route each sub-query to appropriate tool (semantic search, BM25, table lookup, date filter)

### 2. Tool-Use & Retrieval Router
**Function:** Dynamically selects between hybrid document search, structured table lookup, and metadata date filters.

**Dynamic Tool Selection:**
- **hybrid_search**: Dense semantic (FAISS) + sparse BM25 → RRF fusion → cross-encoder rerank
- **table_lookup**: SQL/Pandas for dosage calculations, contraindication tables
- **metadata_date_filter**: Filter chunks by effective_date range (temporal reasoning)
- **web_search_fallback**: Tavily (excluded for CEP compliance; replaced by safe abstention)

**RRF Fusion Algorithm:**
```
RRF_score = Σ (1 / (k + rank_i)) for i = 1 to N
```
Where k = 60 (standard parameter), rank_i = position in ranking

### 3. Relevance & Conflict Grader (Self-Reflection Node)
**Function:** Evaluates retrieved chunks for sufficiency and temporal validity.

**Grading Criteria:**
- **Sufficiency Check**: Do retrieved chunks contain enough evidence to answer?
- **Temporal Validity**: Is the newest effective date respected? Are conflicting policies resolved?
- **Claim Verification**: Can each factual claim be traced to specific [DocID, Sec, Date]?
- **Confidence Score**: High/Medium/Low based on entailment check

**Reflection Logic (Max 3 Iterations):**
```
Iteration 1: Retrieve → Grade → If insufficient → Reformulate query → Retry
Iteration 2: Retrieve → Grade → If still insufficient → Reformulate query → Retry
Iteration 3: Retrieve → Grade → If still insufficient → Abstain (Insufficient verified evidence)
```

**Query Reformulation Strategies:**
- Expand with synonyms/related terms
- Remove ambiguous modifiers
- Explicitly request temporal scope
- Decompose further into simpler sub-queries

### 4. Grounded Synthesizer & Citation Verifier
**Function:** Generates final response with inline chunk-level citations and runs post-generation entailment check.

**Answer Generation:**
- LLM generates response grounded strictly in retrieved chunk evidence
- Each sentence/claim paired with [DocID, Section, Page, Effective Date]

**Claim-Level Citation Verification:**
- Post-generation entailment check: verify each generated claim entailed by at least one retrieved chunk
- Unsupported claims trigger: either (a) citation correction or (b) abstention

**Safe Abstention Policy:**
- If < 90% of claims can be verified against evidence → output: "Insufficient verified evidence"
- If query is about off-corpus drug/scenario → automatic abstention
- Never fabricate citations or plausible-sounding medical advice

**Inline Citation Format:**
```
[DocID: clinical_guideline_2023, Sec: 4.2, Date: 2023-03-15, Page: 12]
```

---

## Hybrid Retrieval Pipeline (Detailed)

```
USER QUERY
        │
        ▼
1. Query pre-processing (normalize, extract entities)
        │
        ▼
2. Dense retrieval (FAISS semantic search)
   - Query embedding via Ollama (bge-m3 or all-MiniLM-L6-v2)
   - Top-20 candidates by cosine similarity
        │
        ▼
3. Sparse retrieval (BM25)
   - Tokenize query, compute BM25 scores
   - Top-20 candidates by keyword match
        │
        ▼
4. Reciprocal Rank Fusion (RRF)
   - Combine rankings: 1/(60+rank_semantic) + 1/(60+rank_bm25)
   - Deduplicate chunks, rank by combined RRF score
        │
        ▼
5. Metadata filtering
   - Apply effective_date filters, document_category filters
   - Remove temporally superseded chunks
        │
        ▼
6. Cross-encoder reranking
   - Model: ms-marco-MiniLM-L-6-v2
   - Re-rank top-20 → top-5 by query-document relevance
        │
        ▼
7. Final top-k retrieval (k=5 or k=10)
   - Return with full metadata for agent consumption
```

---

## Engineering Constraints

| Constraint | Specification | Implementation |
|------------|--------------|----------------|
| **Latency Budget** | P95 < 12.0s multi-hop / < 4.0s single-hop | - Parallel semantic + BM25 retrieval<br>- Cached embeddings for repeated queries<br>- Top-k control (initial 20, final 5)<br>- Cross-encoder on reduced set |
| **Compute & Cost Efficiency** | Open-weights models via Ollama; < 4,500 tokens/query | - llama3.2 via Ollama CPU<br>- all-MiniLM-L6-v2 (384-dim, fast)<br>- bge-m3 via Ollama (quality)<br>- Cross-encoder CPU inference<br>- Token budget enforced programmatically |
| **Zero-Hallucination Abstention** | >= 90% abstention accuracy | - Rule-based claim verification<br>- NLI entailment check<br>- Conservative thresholds<br>- "Insufficient verified evidence" output |
| **Observability & Traceability** | Structured JSON execution traces | - Full pipeline logging at each agent step<br>- 15+ trace fields (plan, retrieval, reflection, synthesis, metrics)<br>- JSON save/load for export |

---

## Evaluation Protocol

### 50-Question Golden Dataset Stratification

| Category | Count | Example Topics |
|----------|-------|----------------|
| Single-hop factual | 15 | "What is the standard adult dosage of Drug X?" |
| Multi-hop cross-document | 15 | "Compare Drug X dosage recommendations between FDA 2020 and EMA 2022" |
| Temporal conflict resolution | 10 | "Which dosage limit supersedes: SOP v1.2 (2021) or FDA bulletin 2023-11?" |
| Unanswerable/out-of-scope | 10 | "What is the dosage for Drug Y (not in corpus)?" |

### Three-Way Ablation Comparison

| Metric | Naive Dense RAG | Hybrid RAG | Full Agentic Hybrid RAG |
|--------|-----------------|------------|-------------------------|
| Recall@5 | Measured | Measured | Measured |
| MRR | Measured | Measured | Measured |
| nDCG@5 | Measured | Measured | Measured |
| RAGAS Faithfulness | Measured | Measured | Measured |
| Exact Match (Tables) | Baseline | Baseline | >= +20% over Naive |
| LLM-Judge Correctness | Baseline | Baseline | >= +20% over Naive |
| P95 Latency (s) | Measured | Measured | < 12.0 (multi-hop) / < 4.0 (single-hop) |
| Tokens/Query | Measured | Measured | Bounded & optimized |
| Abstention Rate | Low (hallucinations) | Medium | >= 90% on off-corpus queries |

### Error Taxonomy

- **Retrieval failure**: Relevant chunk not retrieved (addressed by hybrid/RRF)
- **Temporal conflict**: Outdated policy used (addressed by conflict grader + date filtering)
- **Claim hallucination**: Unsupported claim generated (addressed by citation verifier + abstention)
- **Query misunderstanding**: Query decomposed incorrectly (addressed by planner agent)
- **Insufficient evidence**: No chunks relevant (addressed by safe abstention)

---

## Project Milestones

| Milestone | Timeline | Deliverables |
|-----------|----------|--------------|
| **Milestone 1 (Week 1)** | Corpus Curation & Ingestion Pipeline | Raw/processed corpus, schema design, chunking strategy rationale, Golden Evaluation Dataset (50 Q&A pairs) |
| **Milestone 2 (Week 2)** | Agentic Control Graph & Guardrails | Multi-step query planner, tool router, self-reflection evidence grader, temporal conflict resolver, citation verifier |
| **Final Deliverables** | Ablation Study, Technical Report & Live Demo | Clean Git repository (Docker/reproducible setup), interactive UI/CLI with execution trace viewer, IEEE-style technical report (8-10 pages) analyzing failure cases and latency-accuracy trade-offs |

---

## Assessment Rubric (100 Marks)

| Criterion | Weight | Exemplary (85-100%) | Developing (< 60%) |
|-----------|--------|----------------------|---------------------|
| **Hybrid Ingestion & Retrieval** | 20% | Preserves tables & temporal metadata; hybrid RRF + reranking measurably outperforms single-index similarity | Flat text chunking; loses table structure; relies solely on basic vector similarity |
| **Agentic Architecture & Control Flow** | 30% | Clean state machine with query decomposition, tool routing, bounded self-reflection loops, graceful error correction | Linear prompt chain without genuine branching, tool selection, or self-correction |
| **Temporal Reasoning & Hallucination Guardrails** | 20% | Reliably resolves superseded policies, enforces inline citations, enforces >= 90% abstention on unanswerable queries | Mixes outdated and new guidelines; fabricates citations; fails to abstain |
| **Empirical Evaluation & Ablation Analysis** | 20% | Rigorous 50-question benchmark with error taxonomy and retrieval/faithfulness metrics and latency/cost plots | Anecdotal cherry-picked screenshots without quantitative metrics |
| **Code Quality, Traceability & Defense** | 10% | Modular, reproducible codebase with full JSON execution traces and articulate logs; able to explain design trade-offs | Hardcoded keys/paths, missing trace logs, unable to explain system failures |