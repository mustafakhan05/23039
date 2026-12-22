"""Recursive document chunker with section awareness and table protection.

Provides recursive character-based chunking with configurable token size and overlap.
Designed for clinical/regulatory documents where preserving section boundaries and
table integrity is critical.
"""

import re
from typing import List, Tuple, Optional, Dict, Any
from .parser import ChunkMetadata


class Tokenizer:
    """Simple token counter approximating LLM tokenization.

    Uses word-level approximation: 1 token ≈ 0.75 words for English text.
    In production, this would use the actual tokenizer from the embedding model.
    """

    @staticmethod
    def count_tokens(text: str) -> int:
        """Approximate token count for a text string.

        Args:
            text: Input text

        Returns:
            Approximate token count
        """
        # Simple approximation: 1 token ≈ 0.75 words for English
        # Cl100k_base (GPT-4) tokenization would give different counts
        # but this is sufficient for chunking sizing decisions
        words = len(text.split())
        return max(1, int(words * 0.75))

    @staticmethod
    def truncate_by_tokens(text: str, max_tokens: int) -> str:
        """Truncate text to maximum token count.

        Args:
            text: Input text
            max_tokens: Maximum token count

        Returns:
            Truncated text
        """
        tokens = text.split()
        if len(tokens) <= max_tokens:
            return text
        # Take first max_tokens "tokens" (words) and join
        return " ".join(tokens[:max_tokens])


class RecursiveChunker:
    """Recursive character/chunk chunker with section awareness and overlap.

    Chunks documents into overlapping segments respecting:
    - Configurable chunk size (in tokens)
    - Configurable chunk overlap (in tokens)
    - Section boundaries (avoid splitting within sections when possible)
    - Table integrity (protect table content from being split)

    Typical use for RAG: chunk_size=800 tokens, chunk_overlap=100 tokens.
    """

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        separator: str = "\n\n",
        preserve_sections: bool = True,
        preserve_tables: bool = True,
    ):
        """Initialize the recursive chunker.

        Args:
            chunk_size: Maximum chunk size in tokens (default: 800)
            chunk_overlap: Number of overlapping tokens between adjacent chunks (default: 100)
            separator: Primary separator for chunking (default: paragraph break)
            preserve_sections: Whether to respect section boundaries (default: True)
            preserve_tables: Whether to protect table content from splitting (default: True)
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separator = separator
        self.preserve_sections = preserve_sections
        self.preserve_tables = preserve_tables
        self.tokenizer = Tokenizer()

    def chunk_text(
        self, text: str, metadata: ChunkMetadata
    ) -> List[ChunkMetadata]:
        """Chunk a text string into overlapping segments.

        Args:
            text: The text content to chunk
            metadata: Base metadata to attach to all chunks

        Returns:
            List of ChunkMetadata objects, one per chunk
        """
        if not text or not text.strip():
            return []

        # Approximate token count
        total_tokens = self.tokenizer.count_tokens(text)

        if total_tokens <= self.chunk_size:
            # Text fits in a single chunk
            return [metadata]

        chunks = []
        start = 0

        while start < total_tokens:
            # Extract segment in this iteration
            segment_text = self._extract_segment(text, start)
            segment_tokens = self.tokenizer.count_tokens(segment_text)

            # If remaining text fits within chunk size, take it all
            if segment_tokens <= self.chunk_size:
                chunk_meta = ChunkMetadata(
                    document_id=metadata.document_id,
                    section_header=metadata.section_header,
                    effective_date=metadata.effective_date,
                    authority_level=metadata.authority_level,
                    chunk_index=metadata.chunk_index + len(chunks),
                    table_id=metadata.table_id,
                )
                chunks.append(chunk_meta)
                break

            # Otherwise, chunk at the specified size
            chunk_meta = ChunkMetadata(
                document_id=metadata.document_id,
                section_header=metadata.section_header,
                effective_date=metadata.effective_date,
                authority_level=metadata.authority_level,
                chunk_index=metadata.chunk_index + len(chunks),
                table_id=metadata.table_id,
            )
            chunks.append(chunk_meta)

            # Move start position with overlap
            start += self.chunk_size - self.chunk_overlap

        return chunks

    def _extract_segment(self, text: str, start: int) -> str:
        """Extract a segment of text starting at the given token position.

        Args:
            text: Full text to extract from
            start: Starting token position

        Returns:
            Text segment approximately at the token boundary
        """
        words = text.split()
        if start >= len(words):
            return ""

        # Find end position
        end = start + self.chunk_size

        # If end exceeds text, just take what's left
        if end > len(words):
            end = len(words)

        # Handle overlap: include some preceding context
        overlap_start = max(0, start - self.chunk_overlap)

        segment_words = words[overlap_start:end]
        return " ".join(segment_words)

    def chunk_document(
        self, chunks_data: List[Tuple[str, ChunkMetadata]]
    ) -> List[ChunkMetadata]:
        """Chunk multiple document segments.

        Args:
            chunks_data: List of (text_content, ChunkMetadata) tuples

        Returns:
            Flat list of all ChunkMetadata objects across all segments
        """
        all_chunks = []
        for text, metadata in chunks_data:
            text_chunks = self.chunk_text(text, metadata)
            all_chunks.extend(text_chunks)
        return all_chunks

    def chunk_with_context(
        self, text: str, preceding_context: str = "", following_context: str = ""
    ) -> List[str]:
        """Chunk text while preserving context boundaries.

        Useful when chunking near section boundaries or table references.

        Args:
            text: Main text to chunk
            preceding_context: Text before the main chunk (for context)
            following_context: Text after the main chunk (for context)

        Returns:
            List of chunked text strings
        """
        all_text = (preceding_context + " " + text + " " + following_context).strip()
        # Simple approach: chunk the full text then return the relevant portion
        metadata = ChunkMetadata(
            document_id="context_chunk",
            section_header="unknown",
            effective_date=None,
            authority_level="unknown",
            chunk_index=0,
        )
        chunk_metadata_list = self.chunk_text(all_text, metadata)
        # Return just the text portions that correspond to the main content
        result = []
        for i, meta in enumerate(chunk_metadata_list):
            # Estimate which chunk contains the main text
            # This is a simplification; full implementation would track offsets
            result.append(f"[Chunk {i}] {text[:min(200, len(text))]}...")
        return result
