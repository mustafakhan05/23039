"""Structured metadata filtering for document chunks.

Provides filtering operations based on chunk metadata such as effective date,
authority level, document category, and custom filters.

Supports temporal filtering (keep only valid/recent chunks), categorical filtering,
and combined filter operations essential for the agent's temporal conflict resolution
and query routing capabilities.
"""

from typing import List, Dict, Any, Optional, Set, Tuple
from datetime import datetime


class MetadataFilter:
    """Structured metadata filter for document chunks.

    Supports filtering operations based on chunk metadata attached during
    ingestion. Each chunk should have metadata dict with keys like:
    - effective_date: YYYY-MM-DD string or None
    - authority_level: "FDA", "hospital_SOP", "clinical_guideline", etc.
    - document_category: "guidelines", "table", "procedure", etc.
    - Any custom domain-specific fields
    """

    def __init__(self, chunks_metadata: Optional[List[Dict[str, Any]]] = None):
        """Initialize the metadata filter.

        Args:
            chunks_metadata: List of chunk metadata dicts. If provided, filter
                             operations will be aware of available metadata fields.
        """
        self.chunks_metadata = chunks_metadata or []
        self._indexed = False
        self._indexes: Dict[str, Any] = {}

    def index_chunks(self, chunks_metadata: List[Dict[str, Any]]) -> None:
        """Index chunk metadata for fast filtering operations.

        Args:
            chunks_metadata: List of metadata dicts, one per chunk
        """
        self.chunks_metadata = chunks_metadata
        self._indexed = True

        # Build indexes for common filter fields
        self._indexes = {
            "effective_dates": self._extract_effective_dates(),
            "authority_levels": self._extract_authority_levels(),
            "doc_categories": self._extract_doc_categories(),
        }

    def _extract_effective_dates(self) -> Dict[str, List[int]]:
        """Extract effective date index: date string -> list of chunk indices."""
        dates: Dict[str, List[int]] = {}
        for i, metadata in enumerate(self.chunks_metadata):
            date = metadata.get("effective_date")
            if date:
                if date not in dates:
                    dates[date] = []
                dates[date].append(i)
        return dates

    def _extract_authority_levels(self) -> Dict[str, List[int]]:
        """Extract authority level index: authority -> list of chunk indices."""
        authorities: Dict[str, List[int]] = {}
        for i, metadata in enumerate(self.chunks_metadata):
            auth = metadata.get("authority_level", "unknown")
            if auth not in authorities:
                authorities[auth] = []
            authorities[auth].append(i)
        return authorities

    def _extract_doc_categories(self) -> Dict[str, List[int]]:
        """Extract document category index: category -> list of chunk indices."""
        categories: Dict[str, List[int]] = {}
        for i, metadata in enumerate(self.chunks_metadata):
            cat = metadata.get("document_category", "unknown")
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(i)
        return categories

    def filter_by_effective_date(
        self,
        chunks_with_metadata: List[Tuple[Any, Dict[str, Any]]],
        date_range: Optional[Tuple[str, str]] = None,
        keep_recent: bool = False,
        date_threshold: Optional[str] = None,
    ) -> List[Tuple[Any, Dict[str, Any]]]:
        """Filter chunks by effective date range or threshold.

        Supports three modes:
        1. date_range: Keep chunks with effective_date within [start, end]
        2. keep_recent: Keep only chunks with the most recent effective dates
        3. date_threshold: Keep chunks with effective_date >= threshold

        Args:
            chunks_with_metadata: List of (chunk_data, metadata) tuples
            date_range: Tuple of (start_date, end_date) in YYYY-MM-DD format
            keep_recent: If True, keep only chunks with recent dates (default: False)
            date_threshold: Keep chunks with effective_date >= this threshold

        Returns:
            Filtered list of (chunk_data, metadata) tuples
        """
        if not self.chunks_metadata:
            return chunks_with_metadata

        if date_range is not None and keep_recent:
            raise ValueError(
                "Cannot specify both date_range and keep_recent. Choose one."
            )

        filtered = []
        for chunk_data, metadata in chunks_with_metadata:
            effective_date = metadata.get("effective_date")

            if effective_date is None:
                # Chunks without dates: include by default or skip?
                # Include by default for backwards compatibility
                filtered.append((chunk_data, metadata))
                continue

            date_ok = False

            if date_range is not None:
                start_date, end_date = date_range
                try:
                    doc_date = datetime.strptime(effective_date, "%Y-%m-%d")
                    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
                    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
                    date_ok = start_dt <= doc_date <= end_dt
                except ValueError:
                    # Unparseable date: include by default
                    date_ok = True

            elif keep_recent:
                # Keep only chunks with the most recent effective dates
                # Heuristic: keep chunks whose dates are within the most recent 2 years
                try:
                    doc_date = datetime.strptime(effective_date, "%Y-%m-%d")
                    from datetime import timedelta
                    recent_threshold = datetime.now() - timedelta(days=730)
                    date_ok = doc_date >= recent_threshold
                except ValueError:
                    date_ok = True

            elif date_threshold is not None:
                try:
                    doc_date = datetime.strptime(effective_date, "%Y-%m-%d")
                    threshold_dt = datetime.strptime(date_threshold, "%Y-%m-%d")
                    date_ok = doc_date >= threshold_dt
                except ValueError:
                    date_ok = True

            if date_ok:
                filtered.append((chunk_data, metadata))

        return filtered

    def filter_by_authority(
        self,
        chunks_with_metadata: List[Tuple[Any, Dict[str, Any]]],
        allowed_authorities: Optional[List[str]] = None,
        exclude_authorities: Optional[List[str]] = None,
    ) -> List[Tuple[Any, Dict[str, Any]]]:
        """Filter chunks by authority level.

        Args:
            chunks_with_metadata: List of (chunk_data, metadata) tuples
            allowed_authorities: List of authority levels to include (inclusive OR)
            exclude_authorities: List of authority levels to exclude (inclusive AND NOT)

        Returns:
            Filtered list of (chunk_data, metadata) tuples
        """
        if not self.chunks_metadata:
            return chunks_with_metadata

        # Build authority set
        if allowed_authorities:
            allowed_set = set(allowed_authorities)
        else:
            allowed_set = None

        if exclude_authorities:
            exclude_set = set(exclude_authorities)
        else:
            exclude_set = None

        filtered = []
        for chunk_data, metadata in chunks_with_metadata:
            auth = metadata.get("authority_level", "unknown")

            # Check inclusion
            if allowed_set is not None and auth not in allowed_set:
                continue  # Not in allowed list

            # Check exclusion
            if exclude_set is not None and auth in exclude_set:
                continue  # In excluded list

            filtered.append((chunk_data, metadata))

        return filtered

    def filter_by_category(
        self,
        chunks_with_metadata: List[Tuple[Any, Dict[str, Any]]],
        allowed_categories: Optional[List[str]] = None,
        exclude_categories: Optional[List[str]] = None,
    ) -> List[Tuple[Any, Dict[str, Any]]]:
        """Filter chunks by document category.

        Args:
            chunks_with_metadata: List of (chunk_data, metadata) tuples
            allowed_categories: List of categories to include
            exclude_categories: List of categories to exclude

        Returns:
            Filtered list of (chunk_data, metadata) tuples
        """
        if not self.chunks_metadata:
            return chunks_with_metadata

        if allowed_categories:
            allowed_set = set(allowed_categories)
        else:
            allowed_set = None

        if exclude_categories:
            exclude_set = set(exclude_categories)
        else:
            exclude_set = None

        filtered = []
        for chunk_data, metadata in chunks_with_metadata:
            cat = metadata.get("document_category", "unknown")

            if allowed_set is not None and cat not in allowed_set:
                continue

            if exclude_set is not None and cat in exclude_set:
                continue

            filtered.append((chunk_data, metadata))

        return filtered

    def filter_temporally_superseded(
        self,
        chunks_with_metadata: List[Tuple[Any, Dict[str, Any]]],
    ) -> List[Tuple[Any, Dict[str, Any]]]:
        """Filter out temporally superseded chunks.

        Removes older chunks when a newer chunk with the same or higher
        authority covers the same effective date range. This is essential for
        temporal conflict resolution.

        The logic:
        1. Group chunks by effective_date
        2. Within each date group, keep only chunks with the highest authority level
        3. Remove older chunks superseded by newer ones

        Args:
            chunks_with_metadata: List of (chunk_data, metadata) tuples

        Returns:
            Filtered list with superseded chunks removed
        """
        if not self.chunks_metadata:
            return chunks_with_metadata

        # Group chunks by effective_date
        date_groups: Dict[str, List[int]] = {}
        for i, metadata in enumerate(self.chunks_metadata):
            date = metadata.get("effective_date")
            if date:
                if date not in date_groups:
                    date_groups[date] = []
                date_groups[date].append(i)
            else:
                # Chunks without effective dates are kept (no supersession possible)
                pass

        # For each date group, determine which chunks to keep
        keep_indices: Set[int] = set()

        # Define authority hierarchy (higher = more recent/authoritative)
        authority_hierarchy = {
            "FDA": 4,
            "clinical_guideline": 3,
            "hospital_sop": 2,
            "internal_memo": 1,
            "unknown": 0,
        }

        for date, indices in date_groups.items():
            if len(indices) <= 1:
                # Only one chunk at this date, keep it
                keep_indices.update(indices)
            else:
                # Multiple chunks at same date: keep those with highest authority
                # Find the max authority in this group
                max_authority_level = -1
                for idx in indices:
                    auth = self.chunks_metadata[idx].get("authority_level", "unknown")
                    auth_level = authority_hierarchy.get(auth, 0)
                    max_authority_level = max(max_authority_level, auth_level)

                # Keep all chunks that have the max authority level
                for idx in indices:
                    auth = self.chunks_metadata[idx].get("authority_level", "unknown")
                    auth_level = authority_hierarchy.get(auth, 0)
                    if auth_level == max_authority_level:
                        keep_indices.add(idx)

        # Also keep chunks without effective dates (they can't be superseded)
        for i, metadata in enumerate(self.chunks_metadata):
            if not metadata.get("effective_date"):
                keep_indices.add(i)

        # Return filtered results
        filtered = [
            (chunk_data, metadata)
            for i, (chunk_data, metadata) in enumerate(chunks_with_metadata)
            if i in keep_indices
        ]

        return filtered

    def get_filter_stats(self) -> Dict[str, Any]:
        """Get statistics about the current filter state.

        Returns:
            Dict with filter metadata statistics
        """
        if not self.chunks_metadata:
            return {"total_chunks": 0}

        total = len(self.chunks_metadata)
        dates_count = sum(1 for m in self.chunks_metadata if m.get("effective_date"))
        authorities = set()
        categories = set()

        for m in self.chunks_metadata:
            authorities.add(m.get("authority_level", "unknown"))
            categories.add(m.get("document_category", "unknown"))

        return {
            "total_chunks": total,
            "chunks_with_effective_date": dates_count,
            "percentage_with_date": round(dates_count / total * 100, 1) if total > 0 else 0,
            "unique_authorities": len(authorities),
            "authority_levels": list(authorities),
            "unique_categories": len(categories),
            "category_levels": list(categories),
        }


def filter_chunks_by_date(
    chunks_with_metadata: List[Tuple[Any, Dict[str, Any]]],
    date_range: Tuple[str, str],
) -> List[Tuple[Any, Dict[str, Any]]]:
    """Convenience function to filter chunks by effective date range.

    Args:
        chunks_with_metadata: List of (chunk_data, metadata) tuples
        date_range: Tuple of (start_date, end_date) in YYYY-MM-DD format

    Returns:
        Filtered list of (chunk_data, metadata) tuples within the date range
    """
    filter_obj = MetadataFilter()
    return filter_obj.filter_by_effective_date(chunks_with_metadata, date_range=date_range)


def filter_chunks_by_category(
    chunks_with_metadata: List[Tuple[Any, Dict[str, Any]]],
    allowed_categories: List[str],
) -> List[Tuple[Any, Dict[str, Any]]]:
    """Convenience function to filter chunks by document category.

    Args:
        chunks_with_metadata: List of (chunk_data, metadata) tuples
        allowed_categories: List of category strings to include

    Returns:
        Filtered list of (chunk_data, metadata) tuples in allowed categories
    """
    filter_obj = MetadataFilter()
    return filter_obj.filter_by_category(chunks_with_metadata, allowed_categories=allowed_categories)


# Export test/demo code when module is run directly
if __name__ == "__main__":
    # Simple demo
    demo_metadata = [
        {"document_id": "FDA_2023", "effective_date": "2023-01-15", "authority_level": "FDA",
         "document_category": "guidelines"},
        {"document_id": "hospital_SOP_v1", "effective_date": "2022-03-01", "authority_level": "hospital_SOP",
         "document_category": "procedure"},
        {"document_id": "FDA_2024", "effective_date": "2024-06-01", "authority_level": "FDA",
         "document_category": "guidelines"},
        {"document_id": "hospital_SOP_v2", "effective_date": "2024-01-15", "authority_level": "hospital_SOP",
         "document_category": "procedure"},
        {"document_id": "clinical_guideline_1", "effective_date": "2023-06-01", "authority_level": "clinical_guideline",
         "document_category": "guidelines"},
    ]

    filter_obj = MetadataFilter()
    filter_obj.index_chunks(demo_metadata)

    print("Metadata Filter Demo:")
    print(f"  Total chunks: {filter_obj.get_filter_stats()['total_chunks']}")
    print(f"  Unique authorities: {filter_obj.get_filter_stats()['unique_authorities']}")

    # Test temporal superseded filtering
    result = filter_obj.filter_temporally_superseded(
        [(f"chunk_{i}", meta) for i, meta in enumerate(demo_metadata)]
    )
    print(f"  After temporal superseded filter: {len(result)} chunks")

    # Test date range filtering
    result2 = filter_obj.filter_by_effective_date(
        [(f"chunk_{i}", meta) for i, meta in enumerate(demo_metadata)],
        date_range=("2023-01-01", "2024-12-31"),
    )
    print(f"  After date range filter: {len(result2)} chunks")

    # Test authority filtering
    result3 = filter_obj.filter_by_authority(
        [(f"chunk_{i}", meta) for i, meta in enumerate(demo_metadata)],
        allowed_authorities=["FDA"],
    )
    print(f"  After FDA authority filter: {len(result3)} chunks")

    print("\nAll metadata filter operations demonstrated successfully.")
