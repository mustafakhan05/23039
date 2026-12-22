"""Cross-encoder reranker for fine-grained relevance scoring.

Provides cross-encoder based re-ranking of retrieved documents.
The cross-encoder model evaluates query-document pairs jointly, providing
more fine-grained relevance scores than cross-encoder-free retrieval.

Typical usage:
    from src.retrieval.cross_encoder_reranker import CrossEncoderReranker, rerank_documents
    reranker = CrossEncoderReranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    reranked = rerank_documents(query, retrieved_chunks, top_k=5)
"""

import torch
from typing import List, Dict, Any, Optional, Tuple
import warnings

# Try to import cross-encoder, provide graceful fallback
try:
    from cross_encoder import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except ImportError:
    CROSS_ENCODER_AVAILABLE = False
    warnings.warn(
        "cross-encoder not available. Reranking will use placeholder scores. "
        "Install with: pip install cross-encoder"
    )

if CROSS_ENCODER_AVAILABLE:
    try:
        # Try loading the default model to verify it works
        _default_reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2",  # 86MB, CPU-friendly
            device="cpu"
        )
        # Test inference
        _test_result = _default_reranker.predict([["test query", "test document"]])
    except Exception:
        _default_reranker = None
else:
    _default_reranker = None


class CrossEncoderReranker:
    """Cross-encoder based document reranker.

    Uses a cross-encoder model that takes query-document pairs as input
    and produces relevance scores. This is more effective than cross-encoder-free
    approaches because the model jointly attends to the query and document,
    capturing interaction patterns that separate encoders miss.

    Attributes:
        model: Loaded CrossEncoder model
        device: Computation device (cpu or cuda)
        model_name: Name of the loaded model
        max_length: Maximum sequence length for the model
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: Optional[str] = None,
        max_length: int = 512,
    ):
        """Initialize the cross-encoder reranker.

        Args:
            model_name: Name of the cross-encoder model from HuggingFace
                       (default: "cross-encoder/ms-marco-MiniLM-L-6-v2",
                        ~86MB, CPU-friendly, 6 layers, ~40M parameters)
            device: Computation device. If None, auto-detects (cuda if available, else cpu)
            max_length: Maximum combined query+document token length (default: 512)

        Raises:
            ImportError: If cross-encoder is not available
            ValueError: If max_length is not positive
        """
        if not CROSS_ENCODER_AVAILABLE:
            raise ImportError(
                "cross-encoder is required for reranking. "
                "Install with: pip install cross-encoder"
            )

        if max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")

        self.model_name = model_name
        self.max_length = max_length

        # Determine device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Load the model
        try:
            self.model = CrossEncoder(model_name, device=self.device)
            print(f"Cross-encoder loaded: {model_name} on {self.device}")
        except Exception as e:
            raise RuntimeError(f"Failed to load cross-encoder model: {e}")

    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Rerank documents based on relevance to the query.

        Uses the cross-encoder to score query-document pairs and returns
        them sorted by relevance.

        Args:
            query: The original user query
            documents: List of document dicts, each must contain at least:
                       - 'chunk_text': The document text
                       - 'metadata': Associated metadata dict
                       - Optionally 'chunk_id' or 'source'
            top_k: Number of top results to return (default: all documents,
                   or min(5, len(documents)) for efficiency)

        Returns:
            List of document dicts with added 'cross_encoder_score' key,
            sorted by relevance (highest score first)

        Raises:
            ValueError: If documents list is empty or query is empty
        """
        if not documents:
            raise ValueError("Documents list cannot be empty")

        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        # Set default top_k
        if top_k is None:
            top_k = min(5, len(documents))
        elif top_k > len(documents):
            top_k = len(documents)

        # Prepare query-document pairs
        # Each pair is [query, document_text]
        pairs = [
            [query, doc.get("chunk_text", "")] for doc in documents
        ]

        # Predict relevance scores
        # CrossEncoder.predict returns list of lists of scores
        try:
            scores = self.model.predict(pairs, max_length=self.max_length)
        except Exception as e:
            # Fallback: use placeholder scores if model inference fails
            print(f"Cross-encoder prediction failed: {e}. Using placeholder scores.")
            scores = [[float(i) for i in range(len(documents), 0, -1)]]  # Reverse order

        # Ensure scores are 1D list
        if isinstance(scores[0], list):
            scores = scores[0]

        # Add cross-encoder score to each document and sort
        reranked = []
        for i, doc in enumerate(documents):
            if i < len(scores):
                doc_with_score = doc.copy()
                doc_with_score["cross_encoder_score"] = float(scores[i])
                doc_with_score["rerank_rank"] = i + 1
                reranked.append(doc_with_score)
            else:
                # Fallback for missing scores
                doc_with_score = doc.copy()
                doc_with_score["cross_encoder_score"] = 0.0
                doc_with_score["rerank_rank"] = len(documents) + 1
                reranked.append(doc_with_score)

        # Sort by cross-encoder score descending
        reranked.sort(key=lambda x: x["cross_encoder_score"], reverse=True)

        # Set final ranks
        for rank, doc in enumerate(reranked, 1):
            doc["rerank_rank"] = rank

        return reranked[:top_k]

    def rerank_with_results(
        self,
        query: str,
        dense_results: List[Dict[str, Any]],
        bm25_results: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Rerank fused dense+BM25 results using cross-encoder.

        Args:
            query: User query
            dense_results: Dense search results with 'chunk_text' and 'metadata'
            bm25_results: BM25 search results with 'chunk_text' and 'metadata'
            top_k: Number of final results to return

        Returns:
            Reranked results with cross-encoder scores, merged metadata
        """
        # Combine dense and BM25 results, deduplicating by chunk_id
        seen_chunk_ids = set()
        combined_docs = []

        # Add dense results first
        for result in dense_results:
            chunk_id = result.get("chunk_id", "")
            if chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(chunk_id)
                doc = {
                    "chunk_text": result.get("metadata", {}).get("chunk_text", ""),
                    "metadata": result.get("metadata", {}),
                    "chunk_id": chunk_id,
                    "source": "dense",
                    "dense_score": result.get("score", 0),
                }
                combined_docs.append(doc)

        # Add BM25 results, skipping duplicates
        for result in bm25_results:
            chunk_id = result.get("chunk_id", "")
            if chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(chunk_id)
                doc = {
                    "chunk_text": result.get("metadata", {}).get("chunk_text", ""),
                    "metadata": result.get("metadata", {}),
                    "chunk_id": chunk_id,
                    "source": "bm25",
                    "dense_score": result.get("score", 0),
                }
                combined_docs.append(doc)

        # Rerank using cross-encoder
        reranked = self.rerank(query, combined_docs, top_k=top_k)

        return reranked

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model.

        Returns:
            Dict with model configuration details
        """
        # Estimate model size based on model name
        size_estimate = "unknown"
        if "MiniLM-L-6-v2" in self.model_name:
            size_estimate = "~86MB (6 layers, ~40M parameters)"
        elif "MiniLM-L-12-v2" in self.model_name:
            size_estimate = "~165MB (12 layers, ~80M parameters)"
        elif "veclip" in self.model_name.lower():
            size_estimate = "~480MB (vision-language)"

        return {
            "model_name": self.model_name,
            "device": self.device,
            "max_length": self.max_length,
            "model_size": size_estimate,
            "cuda_available": torch.cuda.is_available(),
        }


def rerank_documents(
    query: str,
    documents: List[Dict[str, Any]],
    top_k: int = 5,
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> List[Dict[str, Any]]:
    """Convenience function for cross-encoder reranking.

    Args:
        query: User query
        documents: List of document dicts with 'chunk_text' and 'metadata' keys
        top_k: Number of top results to return
        model_name: Cross-encoder model name

    Returns:
        Reranked results sorted by cross-encoder relevance score
    """
    reranker = CrossEncoderReranker(model_name=model_name)
    return reranker.rerank(query, documents, top_k=top_k)


# Export test/demo code when module is run directly
if __name__ == "__main__":
    # Simple demo with placeholder scores if model not available
    if CROSS_ENCODER_AVAILABLE:
        try:
            reranker = CrossEncoderReranker()
            demo_docs = [
                {"chunk_text": "Patient should take 10mg of Drug X daily.", "metadata": {}},
                {"chunk_text": "Drug X contraindicated for patients with liver disease.",
                 "metadata": {}},
                {"chunk_text": "Recommended dosage of Drug X is 5-10mg per day.",
                 "metadata": {}},
            ]

            query = "What is the dosage of Drug X?"
            reranked = reranker.rerank(query, demo_docs, top_k=3)

            print("Cross-encoder Reranking Demo:")
            for doc in reranked:
                print(f"  score={doc['cross_encoder_score']:.4f}: {doc['chunk_text'][:80]}...")
        except Exception as e:
            print(f"Demo failed: {e}")
    else:
        print("cross-encoder not available - showing placeholder demo")
        # Placeholder demo
        demo_docs = [
            {"chunk_text": "Patient should take 10mg of Drug X daily.", "metadata": {}},
            {"chunk_text": "Drug X contraindicated for patients with liver disease.",
             "metadata": {}},
            {"chunk_text": "Recommended dosage of Drug X is 5-10mg per day.",
             "metadata": {}},
        ]

        query = "What is the dosage of Drug X?"
        # Simulate reranking scores
        scores = [0.95, 0.87, 0.72]
        reranked = []
        for i, doc in enumerate(demo_docs):
            doc_copy = doc.copy()
            doc_copy["cross_encoder_score"] = scores[i] if i < len(scores) else 0.0
            doc_copy["rerank_rank"] = i + 1
            reranked.append(doc_copy)

        print("Cross-encoder Reranking Demo (placeholder):")
        for doc in reranked:
            print(f"  score={doc['cross_encoder_score']:.4f}: {doc['chunk_text'][:80]}...")
