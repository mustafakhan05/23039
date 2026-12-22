"""Reciprocal Rank Fusion (RRF) for combining dense + sparse retrieval rankings.

Implements the standard RRF algorithm: score = sum(1 / (k + rank_i)) across all
rankings, where k = 60 is the standard parameter. Results are deduplicated and
ranked by combined RRF score.

The RRF algorithm is parameter-light and scale-free, making it ideal for merging
dense vector search and sparse BM25 results without needing to tune score
normalization across different retrieval systems.
"""

from typing import List, Dict, Any, Tuple, Set, Optional
from collections import defaultdict


def reciprocal_rank_fusion(
    ranking1: List[Dict[str, Any]],
    ranking2: List[Dict[str, Any]],
    k: int = 60,
    top_n: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Fuse two rankings using Reciprocal Rank Fusion.

    The RRF algorithm combines rankings from multiple sources by summing the
    reciprocal of rank plus a constant k. This is parameter-light and scale-free.

    Algorithm:
        For each unique item across both rankings:
            - Find its rank in ranking1 (1-indexed) and ranking2 (1-indexed)
            - Compute RRF_score = 1 / (k + rank1) + 1 / (k + rank2)
        - Rank all items by their combined RRF score
        - Return top-n items

    Args:
        ranking1: First ranking list, dicts with at least 'chunk_id' and 'score' keys
        ranking2: Second ranking list, dicts with at least 'chunk_id' and 'score' keys
        k: RRF constant (default: 60, standard value in production search systems)
        top_n: Return only top-n results (default: all fused results)

    Returns:
        List of dicts with fused results, each containing:
            - 'chunk_id': Unique chunk identifier
            - 'rrf_score': Combined RRF score (lower is better rank, but higher score
              indicates better relevance in our convention)
            - 'rank1': Position in first ranking (1-indexed, or len+1 if not present)
            - 'rank2': Position in second ranking (1-indexed, or len+1 if not present)
            - 'metadata': Combined metadata from both rankings
            - 'source_rankings': ['dense', 'bm25'] indicating original sources

    Raises:
        ValueError: If rankings are empty or lack required keys
    """
    if not ranking1 or not ranking2:
        raise ValueError("Both rankings must be non-empty")

    # Validate required keys
    for i, rank in enumerate([ranking1, ranking2]):
        for j, item in enumerate(rank):
            if "chunk_id" not in item:
                raise ValueError(
                    f"Ranking {i+1}, item {j} missing required 'chunk_id' key"
                )

    # Build rank lookup: chunk_id -> 1-indexed position
    rank_lookup_1 = {}
    for i, item in enumerate(ranking1):
        chunk_id = item["chunk_id"]
        rank_lookup_1[chunk_id] = i + 1  # 1-indexed

    rank_lookup_2 = {}
    for i, item in enumerate(ranking2):
        chunk_id = item["chunk_id"]
        rank_lookup_2[chunk_id] = i + 1  # 1-indexed

    # Get all unique chunk_ids across both rankings
    all_chunk_ids: Set[str] = set(rank_lookup_1.keys()) | set(rank_lookup_2.keys())

    # Compute RRF scores for each chunk
    rrf_scores = {}
    for chunk_id in all_chunk_ids:
        rank1 = rank_lookup_1.get(chunk_id, len(ranking1) + 1)  # Penalized if not found
        rank2 = rank_lookup_2.get(chunk_id, len(ranking2) + 1)  # Penalized if not found

        rrf_score = 1.0 / (k + rank1) + 1.0 / (k + rank2)
        rrf_scores[chunk_id] = rrf_score

    # Sort by RRF score descending (higher score = more relevant)
    sorted_chunk_ids = sorted(all_chunk_ids, key=lambda cid: rrf_scores[cid], reverse=True)

    # Build fused results
    fused_results = []
    for rank, chunk_id in enumerate(sorted_chunk_ids, 1):
        # Get original item data from either ranking
        item1 = next((item for item in ranking1 if item["chunk_id"] == chunk_id), None)
        item2 = next((item for item in ranking2 if item["chunk_id"] == chunk_id), None)

        # Merge metadata: prefer item1's metadata, supplement with item2 if available
        merged_metadata = {}
        if item1:
            merged_metadata.update(item1.get("metadata", {}))
        if item2:
            merged_metadata.update(item2.get("metadata", {}))

        fused_results.append(
            {
                "chunk_id": chunk_id,
                "rrf_score": round(rrf_scores[chunk_id], 6),
                "rank1": rank_lookup_1.get(chunk_id, len(ranking1) + 1),
                "rank2": rank_lookup_2.get(chunk_id, len(ranking2) + 1),
                "merged_rank": rank,
                "metadata": merged_metadata,
                "source_rankings": ["dense", "bm25"],
            }
        )

        # Stop if we've returned top_n results
        if top_n is not None and rank >= top_n:
            break

    return fused_results


def fuse_hybrid_retrieval(
    dense_results: List[Dict[str, Any]],
    bm25_results: List[Dict[str, Any]],
    k: int = 60,
    top_n: int = 20,
) -> List[Dict[str, Any]]:
    """Fuse dense and BM25 retrieval results using RRF.

    Convenience function that extracts chunk_ids from the result formats
    used by the dense and BM25 search functions and fuses them.

    Args:
        dense_results: Results from dense search, each with 'chunk_id' and 'score' keys
        bm25_results: Results from BM25 search, each with 'chunk_id' and 'score' keys
        k: RRF constant (default: 60)
        top_n: Return only top-n fused results (default: 20)

    Returns:
        Fused RRF-ranked results list
    """
    # Extract chunk_ids from results
    dense_ids = [r["chunk_id"] for r in dense_results]
    bm25_ids = [r["chunk_id"] for r in bm25_results]

    # Wrap results in the format expected by reciprocal_rank_fusion
    # (each dict must have 'chunk_id' key)
    dense_wrapped = [{"chunk_id": cid, "score": r["score"], "metadata": r.get("metadata", {})}
                     for cid, r in zip(dense_ids, dense_results)]
    bm25_wrapped = [{"chunk_id": cid, "score": r["score"], "metadata": r.get("metadata", {})}
                    for cid, r in zip(bm25_ids, bm25_results)]

    return reciprocal_rank_fusion(dense_wrapped, bm25_wrapped, k=k, top_n=top_n)


# Export test/demo code when module is run directly
if __name__ == "__main__":
    # Simple demo
    demo_ranking1 = [
        {"chunk_id": "doc_a", "score": 0.9, "metadata": {"authority": "FDA"}},
        {"chunk_id": "doc_b", "score": 0.7, "metadata": {"authority": "hospital_SOP"}},
        {"chunk_id": "doc_c", "score": 0.5, "metadata": {"authority": "FDA"}},
    ]

    demo_ranking2 = [
        {"chunk_id": "doc_b", "score": 0.8, "metadata": {"authority": "clinical_guideline"}},
        {"chunk_id": "doc_d", "score": 0.6, "metadata": {"authority": "FDA"}},
        {"chunk_id": "doc_e", "score": 0.4, "metadata": {"authority": "hospital_SOP"}},
    ]

    fused = reciprocal_rank_fusion(demo_ranking1, demo_ranking2, k=60, top_n=5)
    print("RRF Demo Results:")
    for item in fused:
        print(f"  chunk_id={item['chunk_id']}, rrf_score={item['rrf_score']:.6f}, "
              f"merged_rank={item['merged_rank']}")
