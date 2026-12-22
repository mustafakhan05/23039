"""Dense semantic retrieval using FAISS vector embeddings.

Provides vector similarity search over document embeddings using FAISS (Facebook AI Similarity Search).
Supports both IndexFlatIP (exact search) and IndexIVFFlat (approximate search) depending
on corpus size and latency requirements.

Typical usage:
    from src.retrieval.dense_index import DenseIndex, dense_search
    index = DenseIndex(dimension=384)
    index.add_documents(embeddings, metadata)
    results = dense_search(query_embedding, k=20)
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import warnings

# FAISS import with fallback warning
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    warnings.warn("FAISS not available. Dense retrieval will be disabled.")

if FAISS_AVAILABLE:
    # Check for GPU availability
    try:
        gpu_available = faiss.get_gpu_count() > 0
    except Exception:
        gpu_available = False
else:
    gpu_available = False


class DenseIndex:
    """FAISS-based dense vector index for semantic search.

    Supports both exact search (IndexFlatIP) for small-to-medium corpora
    and approximate search (IndexIVFFlat) for large corpora.

    Attributes:
        dimension: Embedding vector dimension
        index: FAISS index object
        metadata: Chunk metadata aligned with index entries
        use_ivf: Whether IVF index is used (approximate search)
        nlist: Number of clusters for IVF (if used)
    """

    def __init__(self, dimension: int = 384, use_ivf: bool = True, nlist: int = 100):
        """Initialize the dense vector index.

        Args:
            dimension: Embedding vector dimension (default: 384 for all-MiniLM-L6-v2)
            use_ivf: Whether to use IVF index for approximate search (default: True)
            nlist: Number of Voronoi cells for IVF indexing (default: 100)

        Raises:
            ImportError: If FAISS is not available
            ValueError: If dimension is not positive
        """
        if not FAISS_AVAILABLE:
            raise ImportError("FAISS is required for dense retrieval. Install with: pip install faiss-cpu")

        if dimension <= 0:
            raise ValueError(f"dimension must be positive, got {dimension}")

        self.dimension = dimension
        self.use_ivf = use_ivf and nlist > 1

        if self.use_ivf:
            # IndexIVFFlat with inner product similarity
            self.index = faiss.IndexIVFFlat(faiss.IndexFlatIP(dimension), dimension, nlist)
            self.nlist = nlist
        else:
            # IndexFlatIP for exact search
            self.index = faiss.IndexFlatIP(dimension)

        self.metadata: List[Dict[str, Any]] = []
        self.is_trained = False

    def train(self, embeddings: np.ndarray) -> None:
        """Train the IVF index if needed.

        IVF indices require training on a representative sample of embeddings.
        For IndexFlatIP, training is not needed.

        Args:
            embeddings: numpy array of shape (n_samples, dimension)

        Raises:
            ValueError: If embeddings dimension doesn't match index dimension
        """
        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension {embeddings.shape[1]} doesn't match index dimension {self.dimension}"
            )

        if self.use_ivf:
            # Convert to float32 as required by FAISS
            embeddings_float32 = embeddings.astype(np.float32)
            self.index.train(embeddings_float32)
            self.is_trained = True
            print(f"Dense index trained with {len(embeddings)} samples")
        else:
            self.is_trained = True
            print("Dense index (FlatIP) ready - no training required")

    def add_documents(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]]) -> None:
        """Add document embeddings and metadata to the index.

        Args:
            embeddings: numpy array of shape (n_samples, dimension)
            metadata: List of metadata dicts aligned with embeddings

        Raises:
            ValueError: If embeddings and metadata have mismatched lengths
        """
        if len(embeddings) != len(metadata):
            raise ValueError(
                f"Number of embeddings ({len(embeddings)}) must match metadata entries ({len(metadata)})"
            )

        # Ensure float32
        embeddings_float32 = embeddings.astype(np.float32)

        # Train if IVF and not yet trained
        if not self.is_trained and self.use_ivf:
            self.train(embeddings_float32)

        # Add to index
        self.index.add(embeddings_float32)

        # Store metadata aligned with index entries
        self.metadata.extend(metadata)

        print(f"Added {len(embeddings)} documents to dense index. "
              f"Total index size: {self.index.ntotal}")

    def search(self, query_embedding: np.ndarray, k: int = 20) -> List[Dict[str, Any]]:
        """Search for the k most similar documents to the query embedding.

        Args:
            query_embedding: Query vector of shape (dimension,)
            k: Number of results to return (default: 20)

        Returns:
            List of dicts with 'chunk_text', 'metadata', 'score' keys
            Sorted by similarity score (descending)

        Raises:
            RuntimeError: If index is not trained or is empty
        """
        if not self.is_trained:
            raise RuntimeError("Dense index must be trained before search. Call train() first.")

        if self.index.ntotal == 0:
            raise RuntimeError("Dense index is empty. Add documents first.")

        # Ensure float32 and correct shape
        query_float32 = query_embedding.astype(np.float32).reshape(1, -1)

        # Search
        scores, indices = self.index.search(query_float32, min(k, self.index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue  # Skip invalid indices

            result = {
                "score": float(score),  # Inner product similarity
                "metadata": self.metadata[idx].copy() if idx < len(self.metadata) else {},
            }
            results.append(result)

        # Sort by score descending
        results.sort(key=lambda x: x["score"], reverse=True)

        return results

    def save(self, path: str) -> None:
        """Save the FAISS index and metadata to disk.

        Args:
            path: Directory path where index will be saved
        """
        import os
        os.makedirs(path, exist_ok=True)

        # Save FAISS index
        index_path = os.path.join(path, "faiss_index.bin")
        faiss.write_index(self.index, index_path)

        # Save metadata
        metadata_path = os.path.join(path, "metadata.json")
        with open(metadata_path, "w") as f:
            json.dump(self.metadata, f, indent=2, default=str)

        print(f"Dense index saved to {path}")

    @classmethod
    def load(cls, path: str, dimension: int = 384) -> "DenseIndex":
        """Load a FAISS index and metadata from disk.

        Args:
            path: Directory path containing the saved index
            dimension: Embedding dimension (must match saved index)

        Returns:
            Loaded DenseIndex instance

        Raises:
            FileNotFoundError: If index files don't exist
        """
        import os

        index_path = os.path.join(path, "faiss_index.bin")
        metadata_path = os.path.join(path, "metadata.json")

        if not os.path.exists(index_path):
            raise FileNotFoundError(f"FAISS index not found at {index_path}")
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata not found at {metadata_path}")

        # Create new index
        index = cls(dimension=dimension, use_ivf=False)  # Load as FlatIP

        # Load FAISS index
        index.index = faiss.read_index(index_path)
        index.is_trained = True

        # Load metadata
        with open(metadata_path, "r") as f:
            index.metadata = json.load(f)

        print(f"Loaded dense index with {index.index.ntotal} vectors")
        return index

    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the current index.

        Returns:
            Dict with index statistics
        """
        return {
            "dimension": self.dimension,
            "total_vectors": self.index.ntotal if hasattr(self.index, 'ntotal') else 0,
            "is_trained": self.is_trained,
            "use_ivf": self.use_ivf,
            "metadata_entries": len(self.metadata),
        }


def dense_search(
    query_embedding: np.ndarray,
    index: DenseIndex,
    k: int = 20,
) -> List[Dict[str, Any]]:
    """Perform dense semantic search using a pre-built FAISS index.

    Args:
        query_embedding: Query vector of shape (dimension,)
        index: Pre-built DenseIndex instance
        k: Number of results to return

    Returns:
        List of search results sorted by similarity score
    """
    return index.search(query_embedding, k=k)
