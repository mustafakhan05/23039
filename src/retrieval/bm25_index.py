"""Sparse lexical retrieval using BM25 algorithm.

Provides keyword-based search using the BM25 (Best Maximum Matching) ranking function.
Implements the classic BM25 formula with tf-idf weighting and document length normalization.

Typical usage:
    from src.retrieval.bm25_index import BM25Index, bm25_search
    index = BM25Index()
    index.build_index(documents)
    results = bm25_search(query, k=20)
"""

import re
from typing import List, Dict, Any, Optional, Tuple
from collections import Counter

try:
    from rank_bm25 import BM25OkApi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False


class BM25Index:
    """BM25 sparse index for keyword-based retrieval.

    Implements the BM25 ranking function with document length normalization.
    The classic formula: score(D,Q) = sum_idf(q in D) * (idf(q) * (k1 + 1)) /
    (|D| + k1 * (1 - b + b * |D|/avgdl))

    Where:
    - idf(idf(q) = log((N - n_q + 0.5) / (n_q + 0.5) + 1)
    - n_q = number of documents containing term q
    - N = total number of documents
    - k1, b = free parameters (default: k1=1.5, b=0.75)
    - |D| = document length in tokens
    - avgdl = average document length across corpus
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        """Initialize the BM25 index.

        Args:
            k1: BM25 term saturation parameter (default: 1.5, typical range [1.0, 2.0])
            b: BM25 document length normalization parameter (default: 0.75, typical range [0.0, 1.0])

        Raises:
            ImportError: If rank_bm25 is not available
            ValueError: If parameters are out of valid ranges
        """
        if not BM25_AVAILABLE:
            raise ImportError(
                "rank-bm25 is required for BM25 retrieval. "
                "Install with: pip install rank-bm25"
            )

        if k1 <= 0:
            raise ValueError(f"k1 must be positive, got {k1}")
        if not (0 <= b <= 1):
            raise ValueError(f"b must be in [0, 1], got {b}")

        self.k1 = k1
        self.b = b
        self.bm25_index: Optional[BM25OkApi] = None
        self.documents: Optional[List[str]] = None
        self.vocab: Optional[set] = None
        self.avg_doc_len: float = 0.0
        self.N: int = 0

    def build_index(self, documents: List[str]) -> None:
        """Build the BM25 index from a corpus of documents.

        Args:
            documents: List of document text strings

        Raises:
            ValueError: If documents list is empty
        """
        if not documents:
            raise ValueError("Documents list cannot be empty")

        if len(documents) == 0:
            raise ValueError("Documents list is empty")

        # Preprocess documents: tokenize into word lists
        tokenized_documents = [self._tokenize(doc) for doc in documents]

        # Build BM25 index
        self.bm25_index = BM25OkApi(tokenized_documents)
        self.documents = documents
        self.N = len(documents)

        # Calculate average document length
        doc_lengths = [len(tokens) for tokens in tokenized_documents]
        self.avg_doc_len = sum(doc_lengths) / len(doc_lengths) if doc_lengths else 0.0

        # Build vocabulary
        self.vocab = set()
        for tokens in tokenized_documents:
            self.vocab.update(tokens)

        print(f"BM25 index built with {self.N} documents")
        print(f"Average document length: {self.avg_doc_len:.1f} tokens")
        print(f"Vocabulary size: {len(self.vocab)}")

    def search(self, query: str, k: int = 20) -> List[Dict[str, Any]]:
        """Search for the k most relevant documents to the query.

        Args:
            query: Query text string
            k: Number of results to return (default: 20)

        Returns:
            List of dicts with 'doc_id', 'score', 'metadata' keys
            Sorted by BM25 relevance score (descending)

        Raises:
            RuntimeError: If index hasn't been built
        """
        if self.bm25_index is None:
            raise RuntimeError("BM25 index not built. Call build_index() first.")

        # Tokenize query
        query_tokens = self._tokenize(query)

        # Get BM25 scores
        scores = self.bm25_index.get_scores(query_tokens)

        # Get top-k indices
        top_k_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

        results = []
        for idx in top_k_indices:
            results.append(
                {
                    "doc_id": idx,
                    "score": float(scores[idx]),
                    "document": self.documents[idx] if self.documents and idx < len(self.documents) else "",
                    "metadata": {
                        "doc_length": len(self._tokenize(self.documents[idx])) if self.documents else 0,
                    },
                }
            )

        return results

    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text for BM25.

        Uses simple word tokenization (lowercase, split on whitespace and punctuation).
        In production, this could be enhanced with spaCy, NLTK, or custom domain tokenization.

        Args:
            text: Input text

        Returns:
            List of lowercase tokens
        """
        # Lowercase and split on whitespace/punctuation
        text = text.lower()
        # Split on non-alphanumeric characters (except apostrophes within words)
        tokens = re.findall(r"\b[a-z']+\b", text)
        return tokens

    def get_stats(self) -> Dict[str, Any]:
        """Get BM25 index statistics.

        Returns:
            Dict with index statistics
        """
        return {
            "num_documents": self.N,
            "avg_doc_length": round(self.avg_doc_len, 2),
            "vocab_size": len(self.vocab) if self.vocab else 0,
            "k1": self.k1,
            "b": self.b,
            "index_built": self.bm25_index is not None,
        }


def bm25_search(
    query: str,
    documents: List[str],
    k: int = 20,
    k1: float = 1.5,
    b: float = 0.75,
) -> List[Dict[str, Any]]:
    """Perform BM25 keyword search on a corpus of documents.

    Convenience function for one-off searches without building a persistent index.

    Args:
        query: Query text string
        documents: List of document text strings
        k: Number of results to return
        k1: BM25 term saturation parameter
        b: BM25 document length normalization parameter

    Returns:
        List of search results sorted by BM25 relevance score
    """
    index = BM25Index(k1=k1, b=b)
    index.build_index(documents)
    return index.search(query, k=k)
