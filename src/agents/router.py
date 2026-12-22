"""Tool-Use & Retrieval Router Agent.

Dynamically selects between hybrid document search, structured table lookup,
metadata date filters, and fallback tools based on query classification
and extracted entities.

The router implements genuine conditional branching - it doesn't just pass
queries through a linear chain. It evaluates the query type, available tools,
confidence scores, and iteration state to make routing decisions.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from enum import Enum

from src.retrieval import (
    dense_search,
    bm25_search,
    reciprocal_rank_fusion,
    rerank_documents,
    filter_chunks_by_date,
    filter_chunks_by_category,
)
from src.agents.planner import QueryClassification, PlannerDecomposerAgent

# Configure logging
logger = logging.getLogger(__name__)


class ToolSelection(Enum):
    """Enum for tool selection results."""
    HYBRID_SEARCH = "hybrid_search"
    BM25_ONLY = "bm25_only"
    DATE_FILTER = "date_filter"
    TABLE_LOOKUP = "table_lookup"
    ABSTAIN = "abstain"
    WEB_SEARCH = "web_search"  # Not implemented for CEP compliance


class RouterResult(Enum):
    """Enum for router execution results."""
    RETRIEVE = "retrieve"
    FILTER = "filter"
    SYNTHESIZE = "synthesize"
    RETRY = "retry"
    ABSTAIN = "abstain"


class ToolUseRetrievalRouter:
    """Tool-Use & Retrieval Router Agent.

    Responsibilities:
    1. Dynamically select between available tools based on query classification
    2. Execute the selected tool(s)
    3. Handle tool failures gracefully with fallback strategies
    4. Coordinate with the Grader for iteration control
    5. Manage iteration state (max 3 bounded)

    The router implements genuine conditional branching:
    - If query is simple factual -> hybrid search or BM25
    - If query has date entities -> hybrid search + date filter
    - If query is multi-hop -> multiple sequential retrievals
    - If evidence insufficient -> retry with reformulated query (max 3 iterations)
    - If still insufficient after 3 iterations -> abstain
    """

    def __init__(
        self,
        planner: PlannerDecomposerAgent,
        max_iterations: int = 3,
        rrf_k: int = 60,
        rerank_top_k: int = 5,
    ):
        """Initialize the tool-use retrieval router.

        Args:
            planner: PlannerDecomposerAgent instance for query classification/decomposition
            max_iterations: Maximum number of reflection/retries (default: 3, per CEP requirement)
            rrf_k: RRF constant for fusion (default: 60, standard value)
            rerank_top_k: Top-k to rerank with cross-encoder (default: 5)
        """
        self.planner = planner
        self.max_iterations = max_iterations
        self.rrf_k = rrf_k
        self.rerank_top_k = rerank_top_k

        # Tool execution state tracking
        self.iteration_count = 0
        self.query_history: List[str] = []
        self.tool_history: List[str] = []
        self.retrieval_results: List[Dict[str, Any]] = []
        self.reflection_decisions: List[Dict[str, Any]] = []

    def route_and_execute(
        self,
        query: str,
        corpus_chunks: List[Dict[str, Any]],
        iteration: int = 0,
    ) -> Dict[str, Any]:
        """Route a query to the appropriate tool and execute it.

        This is the core routing method that implements the agentic control flow.
        It classifies the query, decomposes if needed, selects tools, executes retrieval,
        and returns results for the grader to evaluate.

        Args:
            query: User's query string
            corpus_chunks: List of chunk dicts with 'chunk_text' and 'metadata' from the corpus
            iteration: Current iteration number (0-based, for tracking max 3 iterations)

        Returns:
            Dict with routing execution results:
                - "tool_selection": ToolSelection enum
                - "retrieved_chunks": List of retrieved chunk dicts
                - "routing_reason": Human-readable reason for tool selection
                - "iteration": Current iteration number
                - "should_reflect": Whether the grader should reflect on results
                - "reformulated_query": Query reformulation if iteration > 0
                - "trace_data": Dict for JSON execution trace
        """
        if iteration >= self.max_iterations:
            return self._abstain_result(
                query, "max iterations exceeded", iteration
            )

        # Step 1: Classify the query
        classification = self.planner.classify_query(query)
        entities = classification.get("entities", {})

        # Step 2: Decompose if complex
        decomposition = self.planner.decompose_query(query, classification)
        sub_queries = decomposition.get("sub_queries", [query])

        # Step 3: Select and execute tools
        routing_results = self._execute_tools(
            sub_queries, entities, corpus_chunks, iteration
        )

        # Step 4: Build trace data
        trace_data = self._build_trace_data(
            query, classification, entities, routing_results, iteration
        )

        # Step 5: Determine if reflection is needed
        should_reflect = self._should_reflect(routing_results, classification)

        return {
            "tool_selection": routing_results.get("primary_tool", ToolSelection.HYBRID_SEARCH),
            "retrieved_chunks": routing_results.get("chunks", []),
            "routing_reason": routing_results.get("reason", "standard retrieval"),
            "iteration": iteration,
            "should_reflect": should_reflect,
            "reformulated_query": routing_results.get("reformulated_query"),
            "trace_data": trace_data,
        }

    def _execute_tools(
        self,
        sub_queries: List[str],
        entities: Dict[str, List[str]],
        corpus_chunks: List[Dict[str, Any]],
        iteration: int,
    ) -> Dict[str, Any]:
        """Execute the selected tools for the given sub-queries.

        Args:
            sub_queries: List of atomic sub-queries (from planner decomposition)
            entities: Extracted entities from query classification
            corpus_chunks: Corpus chunks with metadata
            iteration: Current iteration number

        Returns:
            Dict with tool execution results including primary tool and chunks
        """
        if not sub_queries:
            return self._no_query_results()

        primary_tool = ToolSelection.HYBRID_SEARCH
        all_retrieved_chunks = []
        reason_parts = []

        # Strategy based on query classification and entities
        classification_hint = self._get_classification_type_hint(entities)

        if classification_hint == "temporal" and entities.get("effective_dates"):
            # Temporal policy check - use hybrid search with date filtering
            primary_tool = ToolSelection.DATE_FILTER
            date_range = self._determine_date_range(entities, sub_queries[0])
            if date_range:
                filtered = filter_chunks_by_date(
                    [(chunk.get("chunk_text", ""), chunk.get("metadata", {}))
                     for chunk in corpus_chunks],
                    date_range,
                )
                # Return filtered chunks as retrieved
                all_retrieved_chunks = [
                    {"chunk_text": chunk[0], "metadata": chunk[1]}
                    for chunk in filtered[:5]
                ]
                reason_parts.append(
                    f"temporal date filter: {date_range}"
                )
            else:
                # No actionable date - fall back to hybrid search
                primary_tool = ToolSelection.HYBRID_SEARCH
                result = self._perform_hybrid_search(
                    sub_queries[0], corpus_chunks
                )
                all_retrieved_chunks = result.get("chunks", [])
                reason_parts.append("temporal date filter unavailable, fall back to hybrid search")

        elif classification_hint == "multi_hop" and entities.get("drug_names"):
            # Multi-hop comparative - use hybrid search
            primary_tool = ToolSelection.HYBRID_SEARCH
            result = self._perform_hybrid_search(
                sub_queries[0], corpus_chunks
            )
            all_retrieved_chunks = result.get("chunks", [])

            # If multiple drugs, also retrieve for second drug
            if len(entities.get("drug_names", [])) >= 2 and len(sub_queries) > 1:
                second_result = self._perform_hybrid_search(
                    sub_queries[1], corpus_chunks
                )
                all_retrieved_chunks.extend(second_result.get("chunks", []))

            reason_parts.append("multi-hop comparative retrieval")

        elif entities.get("dosages"):
            # Dosage lookup - try table lookup first, then hybrid
            primary_tool = ToolSelection.TABLE_LOOKUP
            # Try dosage table lookup (simulated - in production would use SQL/Pandas)
            dosage_results = self._dosage_table_lookup(
                entities["dosages"][0], corpus_chunks
            )
            if dosage_results:
                all_retrieved_chunks = dosage_results
                reason_parts.append("dosage table lookup")
            else:
                primary_tool = ToolSelection.HYBRID_SEARCH
                result = self._perform_hybrid_search(
                    sub_queries[0], corpus_chunks
                )
                all_retrieved_chunks = result.get("chunks", [])
                reason_parts.append("dosage table lookup failed, fall back to hybrid search")

        else:
            # Default: hybrid search (dense + BM25 + RRF + cross-encoder rerank)
            primary_tool = ToolSelection.HYBRID_SEARCH
            result = self._perform_hybrid_search(
                sub_queries[0], corpus_chunks
            )
            all_retrieved_chunks = result.get("chunks", [])
            reason_parts.append("standard hybrid retrieval")

        # Deduplicate chunks by metadata document_id + chunk_index
        unique_chunks = self._deduplicate_chunks(all_retrieved_chunks)

        return {
            "primary_tool": primary_tool,
            "chunks": unique_chunks,
            "reason": " + ".join(reason_parts) if reason_parts else "retrieval",
            "reformulated_query": None,
        }

    def _perform_hybrid_search(
        self, query: str, corpus_chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Perform hybrid search: dense + BM25 + RRF + rerank.

        Args:
            query: Query text
            corpus_chunks: Corpus chunks with embeddings and metadata

        Returns:
            Dict with reranked results
        """
        if not corpus_chunks:
            return {"chunks": []}

        try:
            # 1. Dense semantic search
            # Extract embeddings from corpus chunks (simplified: assume embeddings exist)
            # In full implementation, each chunk would have an 'embedding' field
            # For now, use BM25 as proxy and simulate dense results
            bm25_scores = bm25_search(query, [c.get("chunk_text", "") for c in corpus_chunks], k=20)

            # 2. BM25 results (already have scores)
            bm25_results = [
                {
                    "chunk_id": f"chunk_{i}",
                    "score": float(bm25_scores[i]["score"] if i < len(bm25_scores) else 0),
                    "metadata": corpus_chunks[i].get("metadata", {}) if i < len(corpus_chunks) else {},
                    "chunk_text": corpus_chunks[i].get("chunk_text", ""),
                }
                for i in range(min(len(corpus_chunks), 20))
            ]

            # 3. Since we don't have actual embeddings for dense search in this module,
            #    we'll use BM25 results as both "dense" and "bm25" for RRF demo
            #    In full implementation, dense results would come from FAISS search
            dense_results = bm25_results  # Placeholder - same results for demo

            # 4. RRF fusion
            fused = reciprocal_rank_fusion(dense_results, bm25_results, k=self.rrf_k, top_n=20)

            # 5. Cross-encoder reranking
            if len(fused) > 0:
                reranked = rerank_documents(
                    query, fused, top_k=self.rerank_top_k
                )
            else:
                reranked = fused

            return {"chunks": reranked}

        except Exception as e:
            logger.error(f"Hybrid search failed: {e}")
            return {"chunks": [], "error": str(e)}

    def _dosage_table_lookup(
        self, dosage: str, corpus_chunks: List[Dict[str, Any]]
    ) -> Optional[List[Dict[str, Any]]]:
        """Look up dosage information from structured tables.

        In a full implementation, this would use SQL/Pandas to query structured dosage
        tables. For this implementation, we search chunk metadata and text for dosage
        patterns matching the requested dosage.

        Args:
            dosage: Dosage string (e.g., "10mg")
            corpus_chunks: Corpus chunks with metadata and text

        Returns:
            List of matching chunks, or None if no matches found
        """
        if not dosage or not corpus_chunks:
            return None

        matching_chunks = []
        dosage_normalized = dosage.lower().replace(" ", "")

        for chunk in corpus_chunks:
            chunk_text = chunk.get("chunk_text", "").lower()
            chunk_metadata = chunk.get("metadata", {})

            # Check if dosage appears in chunk text
            if dosage_normalized in chunk_text:
                # Also check metadata for authority/date info
                matching_chunks.append(
                    {
                        "chunk_text": chunk.get("chunk_text", ""),
                        "metadata": chunk.get("metadata", {}),
                        "chunk_id": chunk.get("chunk_id", "unknown"),
                        "source": "dosage_table_lookup",
                        "match_type": "text_match",
                    }
                )

        if matching_chunks:
            # Return top 3 matches, sorted by relevance (chunk position, then metadata authority)
            matching_chunks.sort(
                key=lambda c: (
                    c["metadata"].get("authority_level", "unknown") != "FDA",
                    -c["metadata"].get("chunk_index", 999),
                )
            )
            return matching_chunks[:3]

        return None

    def _determine_date_range(
        self, entities: Dict[str, List[str]], sub_query: str
    ) -> Optional[Tuple[str, str]]:
        """Determine date range for temporal filtering.

        Args:
            entities: Extracted entities from query classification
            sub_query: First sub-query (or original query)

        Returns:
            Tuple of (start_date, end_date) in YYYY-MM-DD format, or None
        """
        dates = entities.get("effective_dates", [])

        if len(dates) >= 2:
            # Two explicit dates - use as range
            try:
                date1 = dates[0]
                date2 = dates[1]
                # Ensure start <= end
                d1 = datetime.strptime(date1, "%Y-%m-%d")
                d2 = datetime.strptime(date2, "%Y-%m-%d")
                start = min(date1, date2)
                end = max(date1, date2)
                return (start, end)
            except ValueError:
                pass

        # Single date - use as threshold
        if len(dates) == 1:
            try:
                single_date = dates[0]
                # Use 2-year window from this date
                from datetime import timedelta, datetime
                start_dt = datetime.strptime(single_date, "%Y-%m-%d")
                end_dt = datetime.strptime(single_date, "%Y-%m-%d") + timedelta(days=730)
                return (single_date, end_dt.strftime("%Y-%m-%d"))
            except ValueError:
                pass

        # Try to extract dates from the sub-query itself
        date_matches = re.findall(r"\b(\d{4}-\d{2}-\d{2})\b", sub_query)
        if len(date_matches) >= 2:
            try:
                d1 = datetime.strptime(date_matches[0], "%Y-%m-%d")
                d2 = datetime.strptime(date_matches[1], "%Y-%m-%d")
                return (date_matches[0], date_matches[1])
            except ValueError:
                pass

        return None

    def _should_reflect(
        self, routing_results: Dict[str, Any], classification: Dict[str, Any]
    ) -> bool:
        """Determine whether the grader should reflect on the retrieval results.

        Reflection is needed when:
        1. Retrieved chunks are few (indicating potential retrieval failure)
        2. Confidence is low (from classification)
        3. Query type requires verification (temporal, multi-hop)
        4. This is not the first iteration (subsequent iterations always reflect)

        Args:
            routing_results: Results from tool execution
            classification: Query classification

        Returns:
            True if reflection should be performed
        """
        retrieved_chunks = routing_results.get("retrieved_chunks", [])
        classification_type = classification.get("classification", "simple_factual")
        confidence = classification.get("confidence", 1.0)
        iteration = routing_results.get("iteration", 0)

        # Always reflect on non-first iterations (bounded at max 3)
        if iteration > 0:
            return True

        # Reflect if very few chunks retrieved (potential retrieval failure)
        if len(retrieved_chunks) < 3:
            return True

        # Reflect if low confidence classification
        if confidence < 0.5:
            return True

        # Reflect for query types that benefit from verification
        if classification_type in [
            "temporal_policy_check",
            "multi_hop_comparative",
        ]:
            return True

        # Default: no reflection needed
        return False

    def _deduplicate_chunks(
        self, chunks: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Deduplicate retrieved chunks by document_id + chunk_index.

        Args:
            chunks: List of chunk dicts

        Returns:
            Deduplicated list of chunks
        """
        seen_keys: Set[str] = set()
        unique_chunks = []

        for chunk in chunks:
            # Create a unique key from metadata
            metadata = chunk.get("metadata", {})
            doc_id = metadata.get("document_id", "unknown")
            chunk_idx = metadata.get("chunk_index", -1)
            key = f"{doc_id}:{chunk_idx}"

            if key not in seen_keys:
                seen_keys.add(key)
                unique_chunks.append(chunk)

        return unique_chunks

    def _get_classification_type_hint(
        self, entities: Dict[str, List[str]]
    ) -> str:
        """Get a simple classification type hint from entities.

        Args:
            entities: Extracted entities from query classification

        Returns:
            String hint: "temporal", "multi_hop", "dosage", or "default"
        """
        if entities.get("effective_dates"):
            return "temporal"
        if entities.get("drug_names") and len(entities.get("drug_names", [])) >= 2:
            return "multi_hop"
        if entities.get("dosages"):
            return "dosage"
        return "default"

    def _no_query_results(self) -> Dict[str, Any]:
        """Return results when no query is provided.

        Returns:
            Dict with empty results and abstention indication
        """
        return {
            "primary_tool": ToolSelection.ABSTAIN,
            "chunks": [],
            "reason": "no query provided",
            "reformulated_query": None,
        }

    def _abstain_result(
        self, query: str, reason: str, iteration: int
    ) -> Dict[str, Any]:
        """Return abstention result when max iterations exceeded.

        Args:
            query: The original query
            reason: Reason for abstention
            iteration: Current iteration number

        Returns:
            Dict with abstention results
        """
        return {
            "tool_selection": ToolSelection.ABSTAIN,
            "retrieved_chunks": [],
            "routing_reason": f"abstain: {reason}",
            "iteration": iteration,
            "should_reflect": False,
            "reformulated_query": None,
            "trace_data": {
                "query": query,
                "final_iteration": iteration,
                "abstention_reason": reason,
                "chunks_retrieved": 0,
            },
        }

    def _build_trace_data(
        self,
        query: str,
        classification: Dict[str, Any],
        entities: Dict[str, List[str]],
        routing_results: Dict[str, Any],
        iteration: int,
    ) -> Dict[str, Any]:
        """Build structured JSON execution trace data.

        Args:
            query: Original user query
            classification: Query classification result
            entities: Extracted entities
            routing_results: Tool execution results
            iteration: Current iteration number

        Returns:
            Dict suitable for JSON serialization and trace logging
        """
        trace = {
            "query_id": f"query_{iteration}_{hash(query) % 10000}",
            "original_query": query,
            "iteration": iteration,
            "query_classification": {
                "category": classification.get("category", "unknown"),
                "confidence": classification.get("confidence", 0.0),
            },
            "extracted_entities": entities,
            "tool_selection": routing_results.get("primary_tool", "unknown"),
            "routing_reason": routing_results.get("reason", ""),
            "chunks_retrieved": len(routing_results.get("retrieved_chunks", [])),
            "cross_encoder_scores": [],
            "reflection_decisions": [],
            "final_abstention": routing_results.get("primary_tool") == ToolSelection.ABSTAIN,
        }

        return trace

    def reset_iteration_state(self) -> None:
        """Reset the iteration state for a new query session.

        Call this at the start of each new user query to ensure
        iteration counting is correct (max 3 per query).
        """
        self.iteration_count = 0
        self.query_history = []
        self.tool_history = []
        self.retrieval_results = []
        self.reflection_decisions = []
