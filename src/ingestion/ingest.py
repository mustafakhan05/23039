"""Document ingestion pipeline structure-aware PDF processing with metadata.

Handles the full ingestion workflow: parse PDF → extract metadata → chunk documents
→ store with rich metadata for later retrieval and temporal reasoning.
"""

import json
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

from .parser import PDFParser, ChunkMetadata
from .chunker import RecursiveChunker


def ingest_document(
    filepath: str,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    parser: Optional[PDFParser] = None,
    chunker: Optional[RecursiveChunker] = None,
) -> Dict[str, Any]:
    """Process a single document through the full ingestion pipeline.

    Args:
        filepath: Path to the PDF document
        chunk_size: Maximum chunk size in tokens (default: 800)
        chunk_overlap: Chunk overlap in tokens (default: 100)
        parser: Optional PDFParser instance (creates default if not provided)
        chunker: Optional RecursiveChunker instance (creates default if not provided)

    Returns:
        Dict with pipeline results including chunks, metadata, and statistics
    """
    if parser is None:
        parser = PDFParser(extract_tables=True, preserve_white_space=False)
    if chunker is None:
        chunker = RecursiveChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    # Step 1: Parse the PDF document
    parse_result = parser.parse_document(filepath)

    # Step 2: Chunk the extracted text with metadata
    raw_chunks = parse_result["chunks"]
    metadatas = parse_result["metadatas"]

    # Build ChunkMetadata objects and chunk each
    chunks_with_metadata = list(zip(raw_chunks, metadatas))
    all_chunk_metadata = chunker.chunk_document(chunks_with_metadata)

    # Convert ChunkMetadata to dicts for serialization
    metadata_dicts = [md.to_dict() for md in all_chunk_metadata]

    # Build result with chunk-text pairs
    result_chunks = []
    for i, metadata in enumerate(all_chunk_metadata):
        # Find the corresponding chunk text
        # Match by index in the original chunks list
        chunk_idx = min(i, len(raw_chunks) - 1)
        chunk_text = raw_chunks[chunk_idx] if chunk_idx < len(raw_chunks) else ""

        result_chunks.append(
            {
                "chunk_text": chunk_text,
                "metadata": metadata_dicts[i] if i < len(metadata_dicts) else metadata_dicts[-1],
            }
        )

    pipeline_result = {
        "source_file": filepath,
        "total_chunks": len(result_chunks),
        "chunks": result_chunks,
        "parser_used": parser.__class__.__name__,
        "chunker_used": chunker.__class__.__name__,
        "chunk_size": chunker.chunk_size,
        "chunk_overlap": chunker.chunk_overlap,
        "extraction_info": {
            "total_raw_text_length": len(parse_result.get("raw_text", "")),
            "pages_processed": parse_result.get("total_chunks", 0),
        },
    }

    return pipeline_result


def ingest_corpus(
    corpus_dir: str,
    output_dir: Optional[str] = None,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> Dict[str, Any]:
    """Process all PDF documents in a corpus directory.

    Args:
        corpus_dir: Directory containing PDF files to ingest
        output_dir: Directory to save processed results (default: corpus/processed/)
        chunk_size: Maximum chunk size in tokens
        chunk_overlap: Chunk overlap in tokens

    Returns:
        Aggregated ingestion results for all documents
    """
    corpus_path = Path(corpus_dir)
    processed_path = Path(output_dir) if output_dir else Path("corpus/processed")

    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    processed_path.mkdir(parents=True, exist_ok=True)

    parser = PDFParser(extract_tables=True, preserve_white_space=False)
    chunker = RecursiveChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    all_results = {
        "documents_processed": 0,
        "total_chunks": 0,
        "documents": [],
        "conflict_pairs_detected": [],
    }

    # Process each PDF in the corpus
    pdf_files = sorted(corpus_path.glob("*.pdf"))

    for pdf_file in pdf_files:
        try:
            result = ingest_document(
                str(pdf_file), chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )

            # Save processed result
            output_file = processed_path / f"{pdf_file.stem}_processed.json"
            with open(output_file, "w") as f:
                json.dump(result, f, indent=2, default=str)

            # Detect potential temporal conflicts
            conflict_info = _detect_temporal_conflicts(result)
            if conflict_info:
                all_results["conflict_pairs_detected"].append(
                    {
                        "document": pdf_file.name,
                        "conflicts": conflict_info,
                    }
            )

            all_results["documents_processed"] += 1
            all_results["total_chunks"] += result["total_chunks"]
            all_results["documents"].append(
                {
                    "filename": pdf_file.name,
                    "chunks": result["total_chunks"],
                    "source": str(pdf_file),
                }
            )

        except Exception as e:
            # Log error but continue with other documents
            print(f"Error processing {pdf_file.name}: {e}")
            continue

    # Save aggregated corpus summary
    summary_file = processed_path / "corpus_summary.json"
    with open(summary_file, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    return all_results


def _detect_temporal_conflicts(
    ingestion_result: Dict[str, Any],
) -> Optional[List[Dict[str, Any]]]:
    """Detect potential temporal conflicts in ingestion results.

    Looks for document chunks with effective dates that may conflict with
    other documents in the corpus (newer updates revoking older protocols).

    Args:
        ingestion_result: Result from ingest_document or ingest_corpus

    Returns:
        List of detected conflict information, or None if no conflicts found
    """
    chunks = ingestion_result.get("chunks", [])
    if not chunks:
        return None

    # Extract chunks with effective dates
    dated_chunks = []
    for chunk in chunks:
        metadata = chunk.get("metadata", {})
        effective_date = metadata.get("effective_date")
        if effective_date:
            dated_chunks.append(
                {
                    "document": metadata.get("document_id", "unknown"),
                    "chunk_index": metadata.get("chunk_index", 0),
                    "effective_date": effective_date,
                    "authority_level": metadata.get("authority_level", "unknown"),
                    "chunk_text": chunk.get("chunk_text", "")[:200],
                }
            )

    if len(dated_chunks) < 2:
        return None

    # Simple conflict detection: look for date patterns that might indicate
    # superseded policies (e.g., two documents with dates within 2 years where
    # one has higher authority)
    conflicts = []
    for i, chunk1 in enumerate(dated_chunks):
        for chunk2 in dated_chunks[i + 1 :]:
            # Check if dates are within 2 years of each other
            try:
                from datetime import datetime

                date1 = datetime.strptime(chunk1["effective_date"], "%Y-%m-%d")
                date2 = datetime.strptime(chunk2["effective_date"], "%Y-%m-%d")

                # If dates within 2 years, flag as potential conflict
                years_diff = abs((date2 - date1).days) / 365.25
                if years_diff <= 2.0:
                    # Higher authority takes precedence
                    auth1 = chunk1["authority_level"]
                    auth2 = chunk2["authority_level"]
                    conflicts.append(
                        {
                            "chunk_a": chunk1,
                            "chunk_b": chunk2,
                            "years_diff": round(years_diff, 2),
                            "type": "temporal_overlap",
                        }
                    )
            except (ValueError, TypeError):
                # Skip chunks with unparseable dates
                continue

    return conflicts if conflicts else None
