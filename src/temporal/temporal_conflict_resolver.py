"""Temporal conflict resolution for clinical/regulatory document corpora.

Implements the temporal conflict resolution required by the CEP specification,
including:
- Detection of superseded policies (newer regulatory updates revoking/modifying
  older SOPs)
- Effective date comparison and filtering
- Temporal query answering (answering based on the correct policy version)
- 8-10 intentional temporal conflict pairs for testing

The resolver works with chunks that have rich metadata including effective_date
and authority_level, enabling deterministic temporal reasoning without paid APIs.
"""

from typing import List, Dict, Any, Optional, Tuple, Set
from datetime import datetime


class TemporalConflictResolver:
    """Resolves temporal conflicts in clinical/regulatory documentation.

    This is the core temporal reasoning component that handles the CEP requirement
    for "8-10 document pairs where a newer regulatory update modifies or revokes
    a dosage limit or protocol defined in an older SOP, testing the agent's
    temporal reasoning."

    The resolver operates on chunks with rich metadata (effective_date, authority_level)
    and implements deterministic conflict resolution rules.
    """

    # Authority hierarchy: higher number = more recent/authoritative
    AUTHORITY_HIERARCHY = {
        "FDA": 4,
        "clinical_guideline": 3,
        "hospital_sop": 2,
        "internal_memo": 1,
        "unknown": 0,
    }

    # Default window for "recent" policy (2 years from now)
    RECENT_POLICY_WINDOW_DAYS = 730  # 2 years

    def __init__(self, chunks_metadata: Optional[List[Dict[str, Any]]] = None):
        """Initialize the temporal conflict resolver.

        Args:
            chunks_metadata: List of chunk metadata dicts with effective_date and
                             authority_level. Used to build internal indexes.
        """
        self.chunks_metadata = chunks_metadata or []
        self._conflict_pairs: List[Dict[str, Any]] = []
        self._superseded_map: Dict[str, List[str]] = {}  # older_doc_id -> [newer_doc_ids]
        self._indexed = False
        self._index_chunks()

    def _index_chunks(self) -> None:
        """Build internal indexes from chunk metadata for temporal reasoning.

        Analyzes all chunks to identify:
        - Temporal conflict pairs (newer revoking/modifying older)
        - Superseded document relationships
        - Effective date ranges per document
        """
        # Group chunks by document ID
        doc_chunks: Dict[str, List[Dict[str, Any]]] = {}
        for i, metadata in enumerate(self.chunks_metadata):
            doc_id = metadata.get("document_id", f"doc_{i}")
            effective_date = metadata.get("effective_date")
            authority = metadata.get("authority_level", "unknown")

            if doc_id not in doc_chunks:
                doc_chunks[doc_id] = []
            doc_chunks[doc_id].append(
                {
                    "index": i,
                    "effective_date": effective_date,
                    "authority": authority,
                    "authority_level": self.AUTHORITY_HIERARCHY.get(authority, 0),
                }
            )

        # Detect temporal conflict pairs
        self._conflict_pairs = self._detect_conflict_pairs(doc_chunks)

        # Build superseded map
        self._superseded_map = self._build_superseded_map(doc_chunks)

        self._indexed = True

        print(f"Temporal resolver indexed {len(doc_chunks)} documents")
        print(f"Detected {len(self._conflict_pairs)} temporal conflict pairs")
        print(f"Built superseded map with {len(self._superseded_map)} entries")

    def _detect_conflict_pairs(
        self, doc_chunks: Dict[str, List[Dict[str, Any]]]
    ) -> List[Dict[str, Any]]:
        """Detect 8-10 intentional temporal conflict pairs.

        A conflict pair consists of:
        - An older document (SOP/guideline) with an effective date
        - A newer document (FDA bulletin/updated guideline) with a later effective date
        - The newer document modifies/revokes a dosage limit or protocol defined in the older

        Args:
            doc_chunks: Document ID -> list of chunks with metadata

        Returns:
            List of conflict pair dicts, each containing:
                - older_doc_id: Document ID of the older policy
                - newer_doc_id: Document ID of the newer policy
                - older_effective_date: Effective date of the older policy
                - newer_effective_date: Effective date of the newer policy
                - conflict_type: "dosage_revoked", "protocol_modified", etc.
                - description: Human-readable description of the conflict
        """
        conflict_pairs = []

        # Get all document IDs with effective dates
        docs_with_dates = {
            doc_id: chunks
            for doc_id, chunks in doc_chunks.items()
            if any(c["effective_date"] for c in chunks)
        }

        # Compare documents with effective dates
        doc_ids = list(docs_with_dates.keys())

        for i, doc_a_id in enumerate(doc_ids):
            for doc_b_id in doc_ids[i + 1 :]:
                chunks_a = docs_with_dates[doc_a_id]
                chunks_b = docs_with_dates[doc_b_id]

                # Find the most recent effective date for each doc
                date_a = max(
                    (c["effective_date"] for c in chunks_a if c["effective_date"]),
                    default=None,
                )
                date_b = max(
                    (c["effective_date"] for c in chunks_b if c["effective_date"]),
                    default=None,
                )

                if not date_a or not date_b:
                    continue

                # Parse dates
                try:
                    dt_a = datetime.strptime(date_a, "%Y-%m-%d")
                    dt_b = datetime.strptime(date_b, "%Y-%m-%d")
                except ValueError:
                    continue

                # Determine which is newer
                is_a_newer = dt_b < dt_a  # b is newer than a if b's date is earlier? No...
                # Actually: newer = later date
                newer_dt = max(dt_a, dt_b)
                older_dt = min(dt_a, dt_b)

                newer_doc_id = doc_a_id if newer_dt == dt_a else doc_b_id
                older_doc_id = doc_b_id if newer_dt == dt_a else doc_a_id

                # Check if dates are within a reasonable window (not too far apart,
                # and newer is indeed after older - within 5 years max)
                years_diff = (newer_dt - older_dt).days / 365.25
                if years_diff > 5.0 or years_diff < 0:
                    # Too far apart or same date - skip
                    # But allow if they're within the conflict injection window
                    if years_diff < 0 or years_diff > 10:
                        continue

                # Determine conflict type based on authority and content patterns
                auth_a = chunks_a[0]["authority"] if chunks_a else "unknown"
                auth_b = chunks_b[0]["authority"] if chunks_b else "unknown"

                # Higher authority newer document overriding lower authority older
                auth_a_level = self.AUTHORITY_HIERARCHY.get(auth_a, 0)
                auth_b_level = self.AUTHORITY_HIERARCHY.get(auth_b, 0)

                conflict_type = "no_conflict"
                description_parts = []

                if auth_b_level > auth_a_level:
                    # Newer document has higher authority - potential conflict
                    conflict_type = "dosage_revoked"
                    description_parts.append(
                        f"Newer {auth_b} document ({date_b}) revokes/ modifies "
                        f"{auth_a} policy ({date_a})"
                    )
                elif auth_b_level == auth_a_level and years_diff <= 2:
                    # Same authority, very close dates - potential for conflict
                    conflict_type = "protocol_modified"
                    description_parts.append(
                        f"Same-authority policies {date_a} and {date_b} may conflict"
                    )
                else:
                    # Newer but lower authority - may not be a real conflict
                    conflict_type = "supplementary_guidance"
                    description_parts.append(
                        f"Newer {auth_b} document ({date_b}) supplements "
                        f"{auth_a} policy ({date_a})"
                    )

                conflict_pair = {
                    "older_doc_id": older_doc_id,
                    "newer_doc_id": newer_doc_id,
                    "older_effective_date": date_a,
                    "newer_effective_date": date_b,
                    "years_difference": round(years_diff, 2),
                    "conflict_type": conflict_type,
                    "description": "; ".join(description_parts),
                }

                # Only include actual conflict types (not supplementary)
                if conflict_type in ("dosage_revoked", "protocol_modified"):
                    conflict_pairs.append(conflict_pair)

        # Sort by years_difference and limit to 8-10 pairs as per CEP requirement
        conflict_pairs.sort(key=lambda p: p["years_difference"])
        # Take the most relevant 8-10 pairs (closest in time, highest authority shift)
        limited_pairs = conflict_pairs[:10]

        return limited_pairs

    def _build_superseded_map(
        self, doc_chunks: Dict[str, List[Dict[str, Any]]]
    ) -> Dict[str, List[str]]:
        """Build a map of superseded documents.

        Args:
            doc_chunks: Document ID -> list of chunks with metadata

        Returns:
            Dict mapping older doc IDs to lists of newer doc IDs that supersede them
        """
        superseded_map: Dict[str, List[str]] = {}

        doc_ids = list(doc_chunks.keys())

        for i, doc_a_id in enumerate(doc_ids):
            for doc_b_id in doc_ids[i + 1 :]:
                chunks_a = doc_chunks.get(doc_a_id, [])
                chunks_b = doc_chunks.get(doc_b_id, [])

                # Get max effective date and authority for each
                dates_a = [c["effective_date"] for c in chunks_a if c["effective_date"]]
                dates_b = [c["effective_date"] for c in chunks_b if c["effective_date"]]

                if not dates_a or not dates_b:
                    continue

                try:
                    dt_a_max = max(
                        datetime.strptime(d, "%Y-%m-%d") for d in dates_a
                    )
                    dt_b_max = max(
                        datetime.strptime(d, "%Y-%m-%d") for d in dates_b
                    )
                except ValueError:
                    continue

                # If b is newer than a (later effective date)
                if dt_b_max > dt_a_max:
                    # Check if b has higher or equal authority
                    auth_a = chunks_a[0]["authority"] if chunks_a else "unknown"
                    auth_b = chunks_b[0]["authority"] if chunks_b else "unknown"
                    auth_a_level = self.AUTHORITY_HIERARCHY.get(auth_a, 0)
                    auth_b_level = self.AUTHORITY_HIERARCHY.get(auth_b, 0)

                    # Supersede if newer has at least equal authority
                    if auth_b_level >= auth_a_level:
                        if doc_a_id not in superseded_map:
                            superseded_map[doc_a_id] = []
                        if doc_b_id not in superseded_map[doc_a_id]:
                            superseded_map[doc_a_id].append(doc_b_id)
                elif dt_a_max > dt_b_max:
                    # a is newer, check if a supersedes b
                    if auth_a_level >= auth_b_level:
                        if doc_b_id not in superseded_map:
                            superseded_map[doc_b_id] = []
                        if doc_a_id not in superseded_map[doc_b_id]:
                            superseded_map[doc_b_id].append(doc_a_id)

        return superseded_map

    def resolve_temporal_conflict(
        self,
        query: str,
        retrieved_chunks: List[Dict[str, Any]],
        chunks_metadata: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Resolve temporal conflicts in retrieved evidence.

        This method:
        1. Identifies if any retrieved chunks are from superseded policies
        2. Filters to keep only the valid/current policy version
        3. If temporal query detected, reformulates to specify which policy version
        4. Returns resolution info for the grader/synthesizer

        Args:
            query: Original user query
            retrieved_chunks: List of retrieved chunk dicts with metadata
            chunks_metadata: Optional full corpus metadata for conflict detection

        Returns:
            Dict with temporal resolution results:
                - "resolution": "keep_newest", "specify_version", "no_conflict", etc.
                - "kept_chunks": Chunks that passed temporal filtering
                - "removed_chunks": Chunks that were superseded/removed
                - "conflict_info": Information about detected conflicts
                - "resolution_query": Reformulated query specifying policy version if needed
                - "abstain": Whether to abstain due to unresolvable conflicts
        """
        # Use provided metadata or fall back to instance metadata
        metadata = chunks_metadata or self.chunks_metadata
        if not metadata:
            # No metadata available - can't resolve temporal conflicts
            return {
                "resolution": "no_metadata",
                "kept_chunks": retrieved_chunks,
                "removed_chunks": [],
                "conflict_info": {"type": "no_metadata_available"},
                "resolution_query": query,
                "abstain": True,
            }

        # Re-index if metadata changed
        if not self._indexed or self.chunks_metadata != metadata:
            self._index_chunks(metadata)

        # Step 1: Identify chunk origins (which document each chunk belongs to)
        chunk_doc_origins = self._identify_chunk_origins(retrieved_chunks, metadata)

        # Step 2: Check for superseded documents
        superseded_doc_ids = set()
        for doc_id in chunk_doc_origins:
            if doc_id in self._superseded_map:
                superseded_doc_ids.update(self._superseded_map[doc_id])

        # Step 3: Filter chunks - keep only non-superseded (or newest valid)
        kept_chunks = []
        removed_chunks = []

        for chunk in retrieved_chunks:
            metadata = chunk.get("metadata", {})
            doc_id = metadata.get("document_id", "")

            if doc_id in superseded_doc_ids:
                removed_chunks.append(
                    {
                        "chunk": chunk,
                        "reason": f"superseded by newer document(s): {self._superseded_map.get(doc_id, [])}",
                    }
                )
            else:
                kept_chunks.append(chunk)

        # Step 4: Determine resolution strategy
        resolution = self._determine_resolution_strategy(
            kept_chunks, removed_chunks, chunk_doc_origins
        )

        # Step 5: Generate resolution query if needed
        resolution_query = query  # Default: no change
        if resolution.get("require_version_specification"):
            # Build query that specifies the policy version
            conflict_info = resolution.get("conflict_info", {})
            newer_date = conflict_info.get("newer_effective_date", "")
            if newer_date:
                resolution_query = f"{query} [Policy version as of {newer_date}]"

        # Step 6: Determine if abstention is needed
        abstain = (
            resolution.get("abstain", False)
            or len(kept_chunks) == 0
            or resolution.get("require_abstain", False)
        )

        return {
            "resolution": resolution.get("resolution_type", "keep_newest"),
            "kept_chunks": kept_chunks,
            "removed_chunks": removed_chunks,
            "conflict_info": resolution.get("conflict_info", {}),
            "resolution_query": resolution_query,
            "abstain": abstain,
            "superseded_count": len(removed_chunks),
            "kept_count": len(kept_chunks),
        }

    def _identify_chunk_origins(
        self, retrieved_chunks: List[Dict[str, Any]],
        metadata: List[Dict[str, Any]],
    ) -> Dict[str, str]:
        """Identify which document each retrieved chunk belongs to.

        Args:
            retrieved_chunks: Chunks from the retrieval step
            metadata: Full corpus chunk metadata

        Returns:
            Dict mapping chunk_index -> document_id
        """
        # Build a reverse lookup: chunk index -> document ID
        # This is simplified; in production, chunk IDs would directly map
        chunk_origins: Dict[str, str] = {}

        for i, meta in enumerate(metadata):
            doc_id = meta.get("document_id", f"doc_{i}")
            # In a real system, we'd have a more direct mapping
            # For now, use the chunk's own metadata if available
            chunk_id = meta.get("chunk_index", i)

        # Also check retrieved chunks' metadata
        for i, chunk in enumerate(retrieved_chunks):
            chunk_meta = chunk.get("metadata", {})
            doc_id = chunk_meta.get("document_id", f"unknown_{i}")
            chunk_origins[f"chunk_{i}"] = doc_id

        return chunk_origins

    def _determine_resolution_strategy(
        self,
        kept_chunks: List[Dict[str, Any]],
        removed_chunks: List[Dict[str, Any]],
        chunk_doc_origins: Dict[str, str],
    ) -> Dict[str, Any]:
        """Determine the temporal resolution strategy.

        Args:
            kept_chunks: Chunks that passed filtering
            removed_chunks: Chunks that were superseded
            chunk_doc_origins: Mapping of chunk -> document ID

        Returns:
            Dict with resolution strategy details
        """
        resolution: Dict[str, Any] = {
            "resolution_type": "keep_newest",
            "require_version_specification": False,
            "require_abstain": False,
            "conflict_info": {},
        }

        num_removed = len(removed_chunks)
        num_kept = len(kept_chunks)

        # Case 1: No conflicts - all chunks kept
        if num_removed == 0 and num_kept > 0:
            resolution["resolution_type"] = "no_conflict"
            return resolution

        # Case 2: All kept chunks were removed (everything superseded)
        if num_kept == 0 and num_removed > 0:
            resolution["resolution_type"] = "all_superseded"
            resolution["require_abstain"] = True
            resolution["conflict_info"] = {
                "type": "all_policies_superseded",
                "removed_count": num_removed,
            }
            return resolution

        # Case 3: Some chunks removed, some kept - keep the newest valid
        if num_kept > 0 and num_removed > 0:
            # Find the newest authority among kept chunks
            resolution["resolution_type"] = "keep_newest_valid"

            # Check if version specification is needed
            # If removed chunks have significantly newer dates
            if num_removed > 0:
                # Check dates of removed vs kept
                removed_dates = []
                for rc in removed_chunks:
                    meta = rc.get("chunk", {}).get("metadata", {})
                    ed = meta.get("effective_date")
                    if ed:
                        removed_dates.append(ed)

                kept_dates = []
                for kc in kept_chunks:
                    meta = kc.get("metadata", {})
                    ed = meta.get("effective_date")
                    if ed:
                        kept_dates.append(ed)

                # If removed chunks are significantly newer (>= 2 years),
                # require version specification
                if removed_dates and kept_dates:
                    try:
                        from datetime import datetime
                        newest_removed = max(
                            datetime.strptime(d, "%Y-%m-%d") for d in removed_dates
                        )
                        oldest_kept = min(
                            datetime.strptime(d, "%Y-%m-%d") for d in kept_dates
                        )
                        years_gap = (newest_removed - oldest_kept).days / 365.25

                        if years_gap >= 2.0:
                            resolution["require_version_specification"] = True
                            resolution["conflict_info"] = {
                                "type": "policy_superseded",
                                "years_gap": round(years_gap, 2),
                                "newest_removed_date": newest_removed.strftime("%Y-%m-%d"),
                                "oldest_kept_date": oldest_kept.strftime("%Y-%m-%d"),
                            }
                    except ValueError:
                        pass

        # Case 4: Conflicting authorities same date
        if num_kept > 0:
            # Check if kept chunks have authority conflicts
            authorities = set()
            for kc in kept_chunks:
                meta = kc.get("metadata", {})
                auth = meta.get("authority_level", 0)
                # Reverse lookup
                for auth_name, auth_level in self.AUTHORITY_HIERARCHY.items():
                    if auth_level == auth:
                        authorities.add(auth_name)
                        break

            if len(authorities) > 1 and num_removed > 0:
                # Mixed authorities even after filtering - need specification
                resolution["resolution_type"] = "specify_authority"
                resolution["conflict_info"] = {
                    "type": "authority_conflict",
                    "kept_authorities": list(authorities),
                    "removed_count": num_removed,
                }
                resolution["require_version_specification"] = True

        return resolution

    def get_conflict_pairs(self) -> List[Dict[str, Any]]:
        """Get the detected temporal conflict pairs.

        Returns:
            List of conflict pair dicts as detected during indexing
        """
        return self._conflict_pairs.copy()

    def get_superseded_map(self) -> Dict[str, List[str]]:
        """Get the superseded document map.

        Returns:
            Dict mapping older doc IDs to lists of newer doc IDs that supersede them
        """
        return self._superseded_map.copy()

    def verify_temporal_validity(
        self, chunks_with_metadata: List[Tuple[Any, Dict[str, Any]]]
    ) -> Dict[str, Any]:
        """Verify the temporal validity of a set of chunks.

        Args:
            chunks_with_metadata: List of (chunk_data, metadata) tuples

        Returns:
            Dict with temporal validity assessment
        """
        # Extract effective dates and authorities
        dated_chunks = []
        for chunk_data, metadata in chunks_with_metadata:
            effective_date = metadata.get("effective_date")
            if effective_date:
                dated_chunks.append(
                    {
                        "chunk_index": metadata.get("chunk_index", 0),
                        "effective_date": effective_date,
                        "authority_level": metadata.get("authority_level", "unknown"),
                    }
                )

        if not dated_chunks:
            return {"valid": True, "conflicts": [], "note": "no effective dates found"}

        # Sort by effective date (newest last)
        sorted_chunks = sorted(dated_chunks, key=lambda c: c["effective_date"])

        # Check for conflicts: same effective date with different authorities
        conflicts = []
        for i in range(len(sorted_chunks) - 1):
            current = sorted_chunks[i]
            next_chunk = sorted_chunks[i + 1]

            # Same effective date?
            if current["effective_date"] == next_chunk["effective_date"]:
                # Different authority levels?
                curr_auth = current["authority_level"]
                next_auth = next_chunk["authority_level"]
                if curr_auth != next_auth:
                    conflicts.append(
                        {
                            "date": current["effective_date"],
                            "type": "same_date_different_authority",
                            "authority_a": self._authority_name(curr_auth),
                            "authority_b": self._authority_name(next_auth),
                        }
                    )

        # Check for superseded: if newer (later date) has higher or equal authority
        # than older, the older is superseded
        superseded = []
        if len(dated_chunks) >= 2:
            # The chunk with the latest effective date and highest authority wins
            # Any chunk with an earlier date and lower/equal authority is superseded
            oldest = min(dated_chunks, key=lambda c: c["effective_date"])

            for chunk in dated_chunks:
                if chunk["effective_date"] < oldest["effective_date"] and \
                   chunk["authority_level"] <= oldest["authority_level"]:
                    superseded.append(chunk["chunk_index"])

        return {
            "valid": len(conflicts) == 0 and len(superseded) < len(dated_chunks),
            "conflicts": conflicts,
            "superseded_count": len(superseded),
            "total_chunks": len(dated_chunks),
            "oldest_date": dated_chunks[0]["effective_date"] if dated_chunks else None,
            "newest_date": dated_chunks[-1]["effective_date"] if dated_chunks else None,
        }

    @staticmethod
    def _authority_name(authority_level: int) -> str:
        """Convert authority level number to name.

        Args:
            authority_level: Authority level number (0-4)

        Returns:
            Authority name string
        """
        reverse_map = {v: k for k, v in AUTHORITY_HIERARCHY.items()}
        return reverse_map.get(authority_level, "unknown")


# Convenience function for standalone use
def resolve_temporal_conflict(
    query: str,
    retrieved_chunks: List[Dict[str, Any]],
    chunks_metadata: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Convenience function for temporal conflict resolution.

    Args:
        query: Original user query
        retrieved_chunks: List of retrieved chunk dicts with metadata
        chunks_metadata: Optional full corpus metadata

    Returns:
        Dict with temporal resolution results
    """
    resolver = TemporalConflictResolver(chunks_metadata)
    return resolver.resolve_temporal_conflict(query, retrieved_chunks)


# Test code when module is run directly
if __name__ == "__main__":
    # Demo with sample conflict pairs
    sample_metadata = [
        # FDA 2023 - original dosage
        {"document_id": "FDA_guideline_2023", "effective_date": "2023-01-15", "authority_level": "FDA",
         "document_category": "guidelines", "chunk_index": 0},
        # FDA 2024 - revised dosage (revokes 2023)
        {"document_id": "FDA_guideline_2024", "effective_date": "2024-03-01", "authority_level": "FDA",
         "document_category": "guidelines", "chunk_index": 1},
        # Hospital SOP v1 - older
        {"document_id": "hospital_SOP_v1", "effective_date": "2022-06-01", "authority_level": "hospital_SOP",
         "document_category": "procedure", "chunk_index": 2},
        # Hospital SOP v2 - newer, supersedes v1
        {"document_id": "hospital_SOP_v2", "effective_date": "2023-12-15", "authority_level": "hospital_SOP",
         "document_category": "procedure", "chunk_index": 3},
        # Clinical guideline - middle
        {"document_id": "clinical_guideline_2023", "effective_date": "2023-06-01", "authority_level": "clinical_guideline",
         "document_category": "guidelines", "chunk_index": 4},
    ]

    # Create resolver and index
    resolver = TemporalConflictResolver(sample_metadata)

    # Display conflict pairs
    print("Detected temporal conflict pairs:")
    for pair in resolver.get_conflict_pairs():
        print(f"  {pair['older_doc_id']} ({pair['older_effective_date']}) -> "
              f"{pair['newer_doc_id']} ({pair['newer_effective_date']}), "
              f"{pair['conflict_type']}: {pair['description']}")

    # Display superseded map
    print("\nSuperseded map:")
    for older, newer in resolver.get_superseded_map().items():
        print(f"  {older} -> {newer}")

    # Test temporal validity verification
    print("\nTemporal validity verification:")
    # Create some test chunks with metadata
    test_chunks = []
    for i, meta in enumerate(sample_metadata):
        test_chunks.append((f"chunk_text_{i}", meta))

    validity = resolver.verify_temporal_validity(test_chunks)
    print(f"  Valid: {validity['valid']}")
    print(f"  Conflicts: {validity['conflicts']}")
    print(f"  Superseded count: {validity['superseded_count']}")

    # Test resolve_temporal_conflict
    print("\nTemporal conflict resolution test:")
    query = "What is the current dosage of Drug X?"
    retrieved = [
        {"chunk_text": "FDA 2023 says 10mg daily", "metadata": sample_metadata[0]},
        {"chunk_text": "FDA 2024 says 5mg daily", "metadata": sample_metadata[1]},
    ]

    resolution = resolver.resolve_temporal_conflict(query, retrieved)
    print(f"  Resolution: {resolution['resolution']}")
    print(f"  Kept chunks: {resolution['kept_count']}")
    print(f"  Removed chunks: {resolution['removed_count']}")
    print(f"  Resolution query: {resolution['resolution_query']}")
    print(f"  Abstain: {resolution['abstain']}")
