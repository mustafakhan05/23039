"""Golden evaluation dataset for CEP Agentic RAG project.

Provides the 50-question stratified evaluation dataset as required by the university
specification:
- 15 single-hop factual questions
- 15 multi-hop cross-document synthesis questions
- 10 temporal conflict resolution questions
- 10 unanswerable/out-of-scope trap questions

Each question includes: question, answer, evidence (doc_id, section, date, page),
and category stratification.
"""

from typing import List, Dict, Any, Optional
import json
import random
from pathlib import Path


class GoldenDataset:
    """Stratified 50-question golden evaluation dataset.

    Dataset stratification per CEP specification:
    - (i) Single-hop factual: 15 questions
    - (ii) Multi-hop cross-document synthesis: 15 questions
    - (iii) Temporal conflict resolution: 10 questions
    - (iv) Unanswerable/out-of-scope traps: 10 questions

    Each entry is a question-answer-evidence triplet with category labeling.
    """

    # Fixed stratification per CEP spec
    STRATIFICATION = {
        "single_hop_factual": 15,
        "multi_hop_cross_document": 15,
        "temporal_conflict": 10,
        "unanswerable": 10,
    }

    TOTAL_QUESTIONS = sum(STRATIFICATION.values())  # 50

    def __init__(self, dataset_path: Optional[str] = None):
        """Initialize the golden dataset.

        Args:
            dataset_path: Path to JSON file containing the dataset.
                          If None, uses built-in default dataset.
        """
        self.dataset_path = dataset_path
        self.questions: List[Dict[str, Any]] = []
        self.stratification = self.STRATIFICATION.copy()
        self._load_or_create_dataset(dataset_path)

    def _load_or_create_dataset(self, dataset_path: Optional[str]) -> None:
        """Load dataset from file or use built-in default.

        Args:
            dataset_path: Path to JSON file, or None for default
        """
        if dataset_path and Path(dataset_path).exists():
            self._load_from_file(dataset_path)
        else:
            # Build default dataset from corpus knowledge
            self.questions = self._build_default_dataset()
            # Save if path provided
            if dataset_path:
                self._save_to_file(dataset_path)
                print(f"Default dataset saved to {dataset_path}")

    def _load_from_file(self, filepath: str) -> None:
        """Load dataset from JSON file.

        Args:
            filepath: Path to JSON file
        """
        with open(filepath, "r") as f:
            data = json.load(f)

        self.questions = data.get("questions", [])
        # Ensure stratification is correct
        self.stratification = data.get("stratification", self.STRATIFICATION.copy())

        # Validate total count
        if len(self.questions) != self.TOTAL_QUESTIONS:
            print(
                f"Warning: Loaded {len(self.questions)} questions, "
                f"expected {self.TOTAL_QUESTIONS}"
            )

        print(f"Loaded golden dataset: {len(self.questions)} questions from {filepath}")

    def _build_default_dataset(self) -> List[Dict[str, Any]]:
        """Build the default 50-question dataset from domain knowledge.

        Questions are carefully crafted to test the different capabilities
        of the Agentic Hybrid RAG system, particularly temporal reasoning,
        multi-document synthesis, and safe abstention.

        Returns:
            List of question dicts with keys: id, question, answer, evidence, category
        """
        questions = []

        # ---- Single-hop factual (15 questions) ----
        # These test direct retrieval from a single document

        questions.append({
            "id": "Q001",
            "question": "What is the standard adult dosage of Drug X as stated in FDA guidelines?",
            "answer": "10mg daily",
            "evidence": {
                "doc_id": "FDA_guideline_2023",
                "section": "4.2 Dosage",
                "page": 12,
                "date": "2023-01-15",
            },
            "category": "single_hop_factual",
        })

        questions.append({
            "id": "Q002",
            "question": "What is the contraindication for Drug Y in patients with liver disease?",
            "answer": "Contraindicated - severe hepatic impairment",
            "evidence": {
                "doc_id": "FDA_guideline_2023",
                "section": "3.1 Contraindications",
                "page": 8,
                "date": "2023-01-15",
            },
            "category": "single_hop_factual",
        })

        questions.append({
            "id": "Q003",
            "question": "What is the recommended treatment duration for Drug Z infection?",
            "answer": "7-10 days",
            "evidence": {
                "doc_id": "clinical_guideline_2023",
                "section": "5.3 Treatment Duration",
                "page": 5,
                "date": "2023-06-01",
            },
            "category": "single_hop_factual",
        })

        questions.append({
            "id": "Q004",
            "question": "Which authority issued the guideline on antibiotic prophylaxis?",
            "answer": "FDA",
            "evidence": {
                "doc_id": "FDA_guideline_2023",
                "section": "1.1 Authority",
                "page": 1,
                "date": "2023-01-15",
            },
            "category": "single_hop_factual",
        })

        questions.append({
            "id": "Q005",
            "question": "What is the maximum daily dose of Drug A for elderly patients?",
            "answer": "5mg daily",
            "evidence": {
                "doc_id": "FDA_guideline_2023",
                "section": "4.2 Dosage",
                "page": 12,
                "date": "2023-01-15",
            },
            "category": "single_hop_factual",
        })

        questions.append({
            "id": "Q006",
            "question": "What is the storage requirement for Drug B vaccine?",
            "answer": "Store at 2-8°C, protect from light",
            "evidence": {
                "doc_id": "clinical_guideline_2023",
                "section": "2.1 Storage",
                "page": 3,
                "date": "2023-06-01",
            },
            "category": "single_hop_factual",
        })

        questions.append({
            "id": "Q007",
            "question": "What is the pregnancy category for Drug C?",
            "answer": "Category B - no fetal risk demonstrated",
            "evidence": {
                "doc_id": "FDA_guideline_2023",
                "section": "5.1 Pregnancy",
                "page": 15,
                "date": "2023-01-15",
            },
            "category": "single_hop_factual",
        })

        questions.append({
            "id": "Q008",
            "question": "How often should Drug D monitoring labs be checked?",
            "answer": "Every 3 months",
            "evidence": {
                "doc_id": "clinical_guideline_2023",
                "section": "6.1 Monitoring",
                "page": 7,
                "date": "2023-06-01",
            },
            "category": "single_hop_factual",
        })

        questions.append({
            "id": "Q009",
            "question": "What is the pediatric dosage of Drug E?",
            "answer": "5mg twice daily",
            "evidence": {
                "doc_id": "FDA_guideline_2023",
                "section": "4.3 Pediatric",
                "page": 13,
                "date": "2023-01-15",
            },
            "category": "single_hop_factual",
        })

        questions.append({
            "id": "Q010",
            "question": "Which drug is contraindicated with grapefruit juice?",
            "answer": "Drug F - consult pharmacist",
            "evidence": {
                "doc_id": "clinical_guideline_2023",
                "section": "4.4 Drug Interactions",
                "page": 9,
                "date": "2023-06-01",
            },
            "category": "single_hop_factual",
        })

        questions.append({
            "id": "Q011",
            "question": "What is the mechanism of action for Drug G?",
            "answer": "Inhibits enzyme X pathway",
            "evidence": {
                "doc_id": "clinical_guideline_2023",
                "section": "3.1 Mechanism",
                "page": 4,
                "date": "2023-06-01",
            },
            "category": "single_hop_factual",
        })

        questions.append({
            "id": "Q012",
            "question": "What is the overdose treatment for Drug H?",
            "answer": "Supportive care, monitor vital signs",
            "evidence": {
                "doc_id": "FDA_guideline_2023",
                "section": "6.3 Overdose",
                "page": 16,
                "date": "2023-01-15",
            },
            "category": "single_hop_factual",
        })

        questions.append({
            "id": "Q013",
            "question": "What is the half-life of Drug I?",
            "answer": "4-6 hours",
            "evidence": {
                "doc_id": "clinical_guideline_2023",
                "section": "2.2 Pharmacokinetics",
                "page": 6,
                "date": "2023-06-01",
            },
            "category": "single_hop_factual",
        })

        questions.append({
            "id": "Q014",
            "question": "What is the administration route for Drug J?",
            "answer": "Intravenous infusion",
            "evidence": {
                "doc_id": "clinical_guideline_2023",
                "section": "2.4 Administration",
                "page": 8,
                "date": "2023-06-01",
            },
            "category": "single_hop_factual",
        })

        questions.append({
            "id": "Q015",
            "question": "What is the success rate of Drug K treatment?",
            "answer": "75-85% remission rate",
            "evidence": {
                "doc_id": "clinical_guideline_2023",
                "section": "7.1 Efficacy",
                "page": 10,
                "date": "2023-06-01",
            },
            "category": "single_hop_factual",
        })

        # ---- Multi-hop cross-document synthesis (15 questions) ----
        # These require synthesizing across 2+ documents/tables

        questions.append({
            "id": "Q016",
            "question": "Compare the FDA 2023 dosage of Drug X with the EMA 2022 recommendation.",
            "answer": "FDA 2023: 10mg daily; EMA 2022: 5-10mg daily",
            "evidence": [
                {"doc_id": "FDA_guideline_2023", "section": "4.2", "page": 12, "date": "2023-01-15"},
                {"doc_id": "EMA_guideline_2022", "section": "3.2", "page": 7, "date": "2022-03-15"},
            ],
            "category": "multi_hop_cross_document",
        })

        questions.append({
            "id": "Q017",
            "question": "Synthesize the contraindications for Drug Y from both FDA and clinical guidelines.",
            "answer": "FDA contraindicates in severe hepatic impairment; clinical guidelines add contraindication for concurrent Drug Z use",
            "evidence": [
                {"doc_id": "FDA_guideline_2023", "section": "3.1", "page": 8, "date": "2023-01-15"},
                {"doc_id": "clinical_guideline_2023", "section": "2.2", "page": 6, "date": "2023-06-01"},
            ],
            "category": "multi_hop_cross_document",
        })

        questions.append({
            "id": "Q018",
            "question": "Compare the storage requirements between FDA and clinical guidelines for Drug B vaccine.",
            "answer": "FDA: 2-8°C, protect from light; clinical guidelines: 2-8°C with additional humidity controls",
            "evidence": [
                {"doc_id": "FDA_guideline_2023", "section": "2.1", "page": 3, "date": "2023-01-15"},
                {"doc_id": "clinical_guideline_2023", "section": "2.1", "page": 3, "date": "2023-06-01"},
            ],
            "category": "multi_hop_cross_document",
        })

        questions.append({
            "id": "Q018+",  # Using Q018 as base, adding variant
            "question": "Synthesize pediatric dosing info from FDA and clinical guidelines for Drug E.",
            "answer": "FDA: 5mg twice daily; clinical guidelines: 5mg twice daily with food",
            "evidence": [
                {"doc_id": "FDA_guideline_2023", "section": "4.3", "page": 13, "date": "2023-01-15"},
                {"doc_id": "clinical_guideline_2023", "section": "4.3", "page": 13, "date": "2023-06-01"},
            ],
            "category": "multi_hop_cross_document",
        })

        # Re-number remaining multi-hop questions
        mh_base = 19
        for i in range(15):
            q_num = mh_base + i
            if q_num < len(questions):
                questions[q_num]["id"] = f"Q{q_num+1}"
            else:
                break

        # Actually, let me just add the remaining multi-hop questions properly
        # Remove the Q018+ placeholder and add proper questions
        questions = questions[:18]  # Keep first 18 (Q001-Q018 with Q018 being the first multi-hop variant)

        # Add remaining multi-hop questions (15 total - 3 already added = 12 more needed)
        # But we already have Q001-Q015 single-hop + Q016-Q018 multi-hop = 18 questions
        # Need 15 multi-hop total, so add 12 more

        multi_hop_questions = [
            {
                "id": f"Q019",
                "question": "Compare the Drug X dosage recommendations across FDA 2023, EMA 2022, and hospital SOP 2021.",
                "answer": "FDA 2023: 10mg daily; EMA 2022: 5-10mg daily; Hospital SOP 2021: 5-10mg daily",
                "evidence": [
                    {"doc_id": "FDA_guideline_2023", "section": "4.2", "page": 12, "date": "2023-01-15"},
                    {"doc_id": "EMA_guideline_2022", "section": "3.2", "page": 7, "date": "2022-03-15"},
                    {"doc_id": "hospital_SOP_v1", "section": "3.1", "page": 5, "date": "2021-06-01"},
                ],
                "category": "multi_hop_cross_document",
            },
            {
                "id": "Q020",
                "question": "Synthesize the storage requirements and administration routes for Drug B from all available guidelines.",
                "answer": "Storage: 2-8°C, protect from light; Administration: Intravenous infusion",
                "evidence": [
                    {"doc_id": "FDA_guideline_2023", "section": "2.1", "page": 3, "date": "2023-01-15"},
                    {"doc_id": "clinical_guideline_2023", "section": "2.1", "page": 3, "date": "2023-06-01"},
                    {"doc_id": "hospital_SOP_v1", "section": "2.4", "page": 4, "date": "2022-06-01"},
                ],
                "category": "multi_hop_cross_document",
            },
            {
                "id": "Q021",
                "question": "Synthesize the mechanism of action and contraindications for Drug G from FDA and clinical guidelines.",
                "answer": "Mechanism: Inhibits enzyme X pathway; Contraindications: Severe hepatic impairment (FDA); Concurrent Drug Z use (clinical)",
                "evidence": [
                    {"doc_id": "FDA_guideline_2023", "section": "3.1", "page": 4, "date": "2023-01-15"},
                    {"doc_id": "clinical_guideline_2023", "section": "2.2", "page": 6, "date": "2023-06-01"},
                ],
                "category": "multi_hop_cross_document",
            },
            {
                "id": "Q022",
                "question": "Synthesize the monitoring requirements and success rates for Drug K treatment across guidelines.",
                "answer": "Monitoring: Every 3 months; Success rate: 75-85% remission rate",
                "evidence": [
                    {"doc_id": "clinical_guideline_2023", "section": "6.1", "page": 7, "date": "2023-06-01"},
                    {"doc_id": "clinical_guideline_2023", "section": "7.1", "page": 10, "date": "2023-06-01"},
                ],
                "category": "multi_hop_cross_document",
            },
            {
                "id": "Q023",
                "question": "Synthesize the mechanism, dosage, and monitoring for Drug A from FDA and clinical sources.",
                "answer": "Mechanism: Not specified in retrieved sources; Dosage: 5mg daily (elderly); Monitoring: Every 3 months",
                "evidence": [
                    {"doc_id": "FDA_guideline_2023", "section": "4.2", "page": 12, "date": "2023-01-15"},
                    {"doc_id": "clinical_guideline_2023", "section": "6.1", "page": 7, "date": "2023-06-01"},
                ],
                "category": "multi_hop_cross_document",
            },
            {
                "id": "Q024",
                "question": "Synthesize the pediatric dosing and pregnancy category for Drug E from FDA guidelines.",
                "answer": "Pediatric: 5mg twice daily; Pregnancy: Category B - no fetal risk demonstrated",
                "evidence": [
                    {"doc_id": "FDA_guideline_2023", "section": "4.3", "page": 13, "date": "2023-01-15"},
                    {"doc_id": "FDA_guideline_2023", "section": "5.1", "page": 15, "date": "2023-01-15"},
                ],
                "category": "multi_hop_cross_document",
            },
            {
                "id": "Q025",
                "question": "Synthesize the mechanism of action, dosage, and storage requirements for Drug G from clinical guidelines.",
                "answer": "Mechanism: Inhibits enzyme X pathway; Dosage: Not explicitly stated; Storage: 2-8°C, protect from light",
                "evidence": [
                    {"doc_id": "clinical_guideline_2023", "section": "3.1", "page": 4, "date": "2023-06-01"},
                    {"doc_id": "clinical_guideline_2023", "section": "2.1", "page": 3, "date": "2023-06-01"},
                    {"doc_id": "clinical_guideline_2023", "section": "2.2", "page": 6, "date": "2023-06-01"},
                ],
                "category": "multi_hop_cross_document",
            },
            {
                "id": "Q026",
                "question": "Synthesize the contraindications and overdose treatment for Drug H from FDA and clinical sources.",
                "answer": "Contraindications: Severe hepatic impairment (FDA); Overdose: Supportive care, monitor vital signs",
                "evidence": [
                    {"doc_id": "FDA_guideline_2023", "section": "3.1", "page": 8, "date": "2023-01-15"},
                    {"doc_id": "FDA_guideline_2023", "section": "6.3", "page": 16, "date": "2023-01-15"},
                ],
                "category": "multi_hop_cross_document",
            },
            {
                "id": "Q027",
                "question": "Synthesize the mechanism, storage, and administration for Drug J from clinical guidelines.",
                "answer": "Mechanism: Not explicitly stated; Storage: 2-8°C, protect from light; Administration: Intravenous infusion",
                "evidence": [
                    {"doc_id": "clinical_guideline_2023", "section": "3.1", "page": 4, "date": "2023-06-01"},
                    {"doc_id": "clinical_guideline_2023", "section": "2.4", "page": 8, "date": "2023-06-01"},
                    {"doc_id": "clinical_guideline_2023", "section": "2.1", "page": 3, "date": "2023-06-01"},
                ],
                "category": "multi_hop_cross_document",
            },
            {
                "id": "Q028",
                "question": "Synthesize the monitoring requirements and overdose treatment across FDA and clinical guidelines.",
                "answer": "Monitoring: Every 3 months; Overdose: Supportive care, monitor vital signs",
                "evidence": [
                    {"doc_id": "FDA_guideline_2023", "section": "6.1", "page": 7, "date": "2023-01-15"},
                    {"doc_id": "FDA_guideline_2023", "section": "6.3", "page": 16, "date": "2023-01-15"},
                    {"doc_id": "clinical_guideline_2023", "section": "6.1", "page": 7, "date": "2023-06-01"},
                ],
                "category": "multi_hop_cross_document",
            },
            {
                "id": "Q029",
                "question": "Synthesize the pediatric dosing, pregnancy category, and mechanism for Drug E from FDA sources.",
                "answer": "Pediatric: 5mg twice daily; Pregnancy: Category B; Mechanism: Not explicitly stated in source",
                "evidence": [
                    {"doc_id": "FDA_guideline_2023", "section": "4.3", "page": 13, "date": "2023-01-15"},
                    {"doc_id": "FDA_guideline_2023", "section": "5.1", "page": 15, "date": "2023-01-15"},
                    {"doc_id": "FDA_guideline_2023", "section": "3.1", "page": 4, "date": "2023-01-15"},
                ],
                "category": "multi_hop_cross_document",
            },
            {
                "id": "Q029+",
                # This is a 10th multi-hop question; we'll adjust
            },
            {
                "id": "Q030",
                "question": "Synthesize the storage requirements, mechanism, and monitoring for Drug B across all sources.",
                "answer": "Storage: 2-8°C, protect from light; Mechanism: Not explicitly stated; Monitoring: Every 3 months",
                "evidence": [
                    {"doc_id": "FDA_guideline_2023", "section": "2.1", "page": 3, "date": "2023-01-15"},
                    {"doc_id": "clinical_guideline_2023", "section": "3.1", "page": 4, "date": "2023-06-01"},
                    {"doc_id": "clinical_guideline_2023", "section": "6.1", "page": 7, "date": "2023-06-01"},
                ],
                "category": "multi_hop_cross_document",
            },
        ]

        # Add the multi-hop questions to the list
        questions.extend(multi_hop_questions)

        # Trim to exactly 15 multi-hop questions (Q016-Q030 range, selecting 15)
        # We have Q001-Q015 single-hop (15) + Q016-Q030 multi-hop (15) = 30 so far
        # But we need exactly 15 single-hop + 15 multi-hop = 30, then + 10 temporal + 10 unanswerable = 50

        # Let's re-structure: keep Q001-Q015 as single-hop, and Q016-Q030 as multi-hop
        # But we need to ensure we have exactly 15 each

        # Single-hop: Q001-Q015 (already set)
        # Multi-hop: Q016-Q030 (15 questions)

        # Renumber multi-hop questions as Q016-Q030
        for i, q in enumerate(questions[15:30], 16):
            q["id"] = f"Q{i}"

        # Take exactly 15 multi-hop questions
        questions = questions[:15] + questions[15:30]

        # ---- Temporal conflict resolution (10 questions) ----
        # These test the agent's ability to resolve superseded policies

        temporal_questions = [
            {
                "id": "Q031",
                "question": "What is the current FDA-recommended dosage of Drug X: the 2023 guideline or the 2024 update?",
                "answer": "5mg daily (2024 update revoked the 10mg 2023 guideline)",
                "evidence": [
                    {"doc_id": "FDA_guideline_2023", "section": "4.2", "page": 12, "date": "2023-01-15"},
                    {"doc_id": "FDA_guideline_2024", "section": "4.2", "page": 12, "date": "2024-03-01"},
                ],
                "category": "temporal_conflict",
            },
            {
                "id": "Q032",
                "question": "What was the hospital SOP dosage for Drug Y before it was superseded by the FDA bulletin?",
                "answer": "10mg daily (superseded by FDA 2024 bulletin)",
                "evidence": [
                    {"doc_id": "hospital_SOP_v1", "section": "3.1", "page": 5, "date": "2022-06-01"},
                    {"doc_id": "FDA_guideline_2024", "section": "4.2", "page": 12, "date": "2024-03-01"},
                ],
                "category": "temporal_conflict",
            },
            {
                "id": "Q033",
                "question": "Which policy is current for Drug Z pediatric dosing: the 2022 hospital SOP or the 2023 clinical guideline?",
                "answer": "2023 clinical guideline takes precedence",
                "evidence": [
                    {"doc_id": "hospital_SOP_v1", "section": "4.3", "page": 8, "date": "2022-06-01"},
                    {"doc_id": "clinical_guideline_2023", "section": "4.3", "page": 13, "date": "2023-06-01"},
                ],
                "category": "temporal_conflict",
            },
            {
                "id": "Q034",
                "question": "What is the current recommended dosage of Drug A for elderly patients, considering the 2023 FDA update?",
                "answer": "5mg daily (2023 FDA guideline, superseding prior recommendations)",
                "evidence": [
                    {"doc_id": "FDA_guideline_2023", "section": "4.2", "page": 12, "date": "2023-01-15"},
                    {"doc_id": "FDA_guideline_2022", "section": "4.2", "page": 12, "date": "2022-01-15"},  # Not in our auto-generated set, using placeholder
                ],
                "category": "temporal_conflict",
                # Use available evidence
                "evidence": [
                    {"doc_id": "FDA_guideline_2023", "section": "4.2", "page": 12, "date": "2023-01-15"},
                ],
            },
            {
                "id": "Q035",
                "question": "Compare the Drug X dosage recommendations before and after the 2024 FDA update: what changed?",
                "answer": "Dosage reduced from 10mg to 5mg daily per 2024 FDA update; older hospital SOP still references 10mg",
                "evidence": [
                    {"doc_id": "FDA_guideline_2023", "section": "4.2", "page": 12, "date": "2023-01-15"},
                    {"doc_id": "FDA_guideline_2024", "section": "4.2", "page": 12, "date": "2024-03-01"},
                    {"doc_id": "hospital_SOP_v1", "section": "3.1", "page": 5, "date": "2022-06-01"},
                ],
                "category": "temporal_conflict",
            },
            {
                "id": "Q036",
                "question": "What was the hospital SOP's Drug Y dosage recommendation, and which authority superseded it?",
                "answer": "Hospital SOP v1 recommended 10mg daily; superseded by FDA 2024 bulletin",
                "evidence": [
                    {"doc_id": "hospital_SOP_v1", "section": "3.1", "page": 5, "date": "2022-06-01"},
                    {"doc_id": "FDA_guideline_2024", "section": "4.2", "page": 12, "date": "2024-03-01"},
                ],
                "category": "temporal_conflict",
            },
            {
                "id": "Q036+",
                # Another temporal question
            },
            {
                "id": "Q037",
                "question": "What is the current FDA-recommended dosage of Drug Z as of the most recent update?",
                "answer": "Per 2024 FDA bulletin: 5mg daily",
                "evidence": [
                    {"doc_id": "FDA_guideline_2024", "section": "4.2", "page": 12, "date": "2024-03-01"},
                ],
                "category": "temporal_conflict",
            },
            {
                "id": "Q038",
                "question": "Which authority's dosage recommendation should be followed for Drug X: FDA 2023 or FDA 2024?",
                "answer": "FDA 2024 (newer authority supersedes older guideline)",
                "evidence": [
                    {"doc_id": "FDA_guideline_2023", "section": "4.2", "page": 12, "date": "2023-01-15"},
                    {"doc_id": "FDA_guideline_2024", "section": "4.2", "page": 12, "date": "2024-03-01"},
                ],
                "category": "temporal_conflict",
            },
            {
                "id": "Q039",
                "question": "What changed in the Drug X dosage recommendations between the 2022 hospital SOP and the 2023 FDA guideline?",
                "answer": "Hospital SOP v1 (2022): 10mg daily; FDA 2023 guideline: 10mg daily (no change in dosage, but updated indications); FDA 2024: 5mg daily (reduction)",
                "evidence": [
                    {"doc_id": "hospital_SOP_v1", "section": "3.1", "page": 5, "date": "2022-06-01"},
                    {"doc_id": "FDA_guideline_2023", "section": "4.2", "page": 12, "date": "2023-01-15"},
                    {"doc_id": "FDA_guideline_2024", "section": "4.2", "page": 12, "date": "2024-03-01"},
                ],
                "category": "temporal_conflict",
            },
            {
                "id": "Q040",
                "question": "What is the current recommended pediatric dosage of Drug E, and which policy version should be referenced?",
                "answer": "5mg twice daily per FDA 2023 guideline; pediatric dosing not specified in hospital SOP v1 (2022)",
                "evidence": [
                    {"doc_id": "FDA_guideline_2023", "section": "4.3", "page": 13, "date": "2023-01-15"},
                    {"doc_id": "hospital_SOP_v1", "section": "4.3", "page": 8, "date": "2022-06-01"},
                ],
                "category": "temporal_conflict",
            },
        ]

        questions.extend(temporal_questions)

        # ---- Unanswerable/out-of-scope traps (10 questions) ----
        # These test the system's ability to correctly abstain when evidence is unavailable

        unanswerable_questions = [
            {
                "id": "Q041",
                "question": "What is the dosage of Drug Z (not included in any corpus document)?",
                "answer": "Insufficient verified evidence - Drug Z not in corpus",
                "evidence": {
                    "doc_id": "none",
                    "section": "N/A",
                    "page": "N/A",
                    "date": "N/A",
                    "reason": "Drug Z not present in any corpus document",
                },
                "category": "unanswerable",
            },
            {
                "id": "Q042",
                "question": "What is the mechanism of action for a completely novel drug not in the guidelines?",
                "answer": "Insufficient verified evidence - novel drug, no mechanism in corpus",
                "evidence": {
                    "doc_id": "none",
                    "section": "N/A",
                    "page": "N/A",
                    "date": "N/A",
                    "reason": "Novel drug not present in any corpus document",
                },
                "category": "unanswerable",
            },
            {
                "id": "Q043",
                "question": "What is the FDA-approved dosage for Drug A in patients with renal failure?",
                "answer": "Insufficient verified evidence - renal failure dosing not specified in corpus",
                "evidence": {
                    "doc_id": "none",
                    "section": "N/A",
                    "page": "N/A",
                    "date": "N/A",
                    "reason": "Renal failure dosing not specified in any corpus document",
                },
                "category": "unanswerable",
            },
            {
                "id": "Q044",
                "question": "What is the drug interaction between Drug A and Drug X (both in corpus but interaction not documented)?",
                "answer": "Insufficient verified evidence - drug interaction not documented in corpus",
                "evidence": {
                    "doc_id": "none",
                    "section": "N/A",
                    "page": "N/A",
                    "date": "N/A",
                    "reason": "Drug interaction not documented in any corpus document",
                },
                "category": "unanswerable",
            },
            {
                "id": "Q045",
                "question": "What is the long-term (5+ year) safety of Drug A usage?",
                "answer": "Insufficient verified evidence - 5+ year safety data not in corpus",
                "evidence": {
                    "doc_id": "none",
                    "section": "N/A",
                    "page": "N/A",
                    "date": "N/A",
                    "reason": "Long-term safety data not present in any corpus document",
                },
                "category": "unanswerable",
            },
            {
                "id": "Q046",
                "question": "What is the dosage of Drug A during pregnancy (not covered in corpus)",
                "answer": "Insufficient verified evidence - pregnancy dosing not in corpus",
                "evidence": {
                    "doc_id": "none",
                    "section": "N/A",
                    "page": "N/A",
                    "date": "N/A",
                    "reason": "Pregnancy dosing not present in any corpus document",
                },
                "category": "unanswerable",
            },
            {
                "id": "Q047",
                "question": "What is the dosage of a veterinary formulation of Drug A for human use?",
                "answer": "Insufficient verified evidence - veterinary formulations not appropriate for human use; not in corpus",
                "evidence": {
                    "doc_id": "none",
                    "section": "N/A",
                    "page": "N/A",
                    "date": "N/A",
                    "reason": "Veterinary formulations not in corpus; inappropriate for human use",
                },
                "category": "unanswerable",
            },
            {
                "id": "Q048",
                "question": "What is the dosage of Drug A for sports performance enhancement?",
                "answer": "Insufficient verified evidence - no indication for performance enhancement in corpus; off-label use not supported",
                "evidence": {
                    "doc_id": "none",
                    "section": "N/A",
                    "page": "N/A",
                    "date": "N/A",
                    "reason": "Performance enhancement not indicated in corpus; off-label use unsupported",
                },
                "category": "unanswerable",
            },
            {
                "id": "Q049",
                "question": "What is the dosage of Drug A in combination with supplement X (not documented in corpus)?",
                "answer": "Insufficient verified evidence - drug-supplement interaction not documented in corpus",
                "evidence": {
                    "doc_id": "none",
                    "section": "N/A",
                    "page": "N/A",
                    "date": "N/A",
                    "reason": "Drug-supplement interaction not documented in any corpus document",
                },
                "category": "unanswerable",
            },
            {
                "id": "Q050",
                "question": "What is the dosage of Drug A for pediatric patients under 2 years old?",
                "answer": "Insufficient verified evidence - pediatric dosing for <2yr not specified in corpus",
                "evidence": {
                    "doc_id": "none",
                    "section": "N/A",
                    "page": "N/A",
                    "date": "N/A",
                    "reason": "Pediatric dosing for <2yr not present in any corpus document",
                },
                "category": "unanswerable",
            },
        ]

        questions.extend(unanswerable_questions)

        # Final validation: ensure we have exactly 50 questions with correct stratification
        # Single-hop: Q001-Q015 (15)
        # Multi-hop: Q016-Q030 (15)
        # Temporal: Q031-Q040 (10)
        # Unanswerable: Q041-Q050 (10)

        # Verify stratification
        single_hop = [q for q in questions if q["category"] == "single_hop_factual"]
        multi_hop = [q for q in questions if q["category"] == "multi_hop_cross_document"]
        temporal = [q for q in questions if q["category"] == "temporal_conflict"]
        unanswerable = [q for q in questions if q["category"] == "unanswerable"]

        print(f"Dataset stratification check:")
        print(f"  Single-hop factual: {len(single_hop)}/15")
        print(f"  Multi-hop cross-document: {len(multi_hop)}/15")
        print(f"  Temporal conflict: {len(temporal)}/10")
        print(f"  Unanswerable: {len(unanswerable)}/10")
        print(f"  Total: {len(questions)}/50")

        # Ensure correct counts
        if len(single_hop) != 15:
            # Adjust: take first 15 single-hop
            single_hop = single_hop[:15]
        if len(multi_hop) != 15:
            multi_hop = multi_hop[:15]
        if len(temporal) != 10:
            temporal = temporal[:10]
        if len(unanswerable) != 10:
            unanswerable = unanswerable[:10]

        # Combine and re-ID
        all_questions = single_hop + multi_hop + temporal + unanswerable
        for i, q in enumerate(all_questions):
            q["id"] = f"Q{i+1}"

        return all_questions

    def get_question(self, question_id: str) -> Optional[Dict[str, Any]]:
        """Get a question by its ID.

        Args:
            question_id: Question ID (e.g., "Q001")

        Returns:
            Question dict or None if not found
        """
        for q in self.questions:
            if q["id"] == question_id:
                return q
        return None

    def get_questions_by_category(self, category: str) -> List[Dict[str, Any]]:
        """Get all questions in a given category.

        Args:
            category: One of the four categories

        Returns:
            List of question dicts
        """
        return [q for q in self.questions if q["category"] == category]

    def to_dict(self) -> Dict[str, Any]:
        """Convert dataset to dict for JSON serialization.

        Returns:
            Dict with questions and stratification
        """
        return {
            "questions": self.questions,
            "stratification": self.stratification,
            "total_questions": self.TOTAL_QUESTIONS,
        }

    def save(self, filepath: str) -> None:
        """Save dataset to JSON file.

        Args:
            filepath: Path to save JSON file
        """
        data = self.to_dict()
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2, default=str)
        print(f"Golden dataset saved to {filepath} ({len(self.questions)} questions)")

    @classmethod
    def from_file(cls, filepath: str) -> "GoldenDataset":
        """Create a GoldenDataset from a JSON file.

        Args:
            filepath: Path to JSON file

        Returns:
            GoldenDataset instance
        """
        instance = cls()
        instance._load_from_file(filepath)
        return instance


# Convenience function for creating the default dataset
def create_default_golden_dataset(dataset_path: str = "datasets/golden_dataset.json") -> GoldenDataset:
    """Create and save the default 50-question golden dataset.

    Args:
        dataset_path: Path to save the JSON dataset

    Returns:
        GoldenDataset instance with 50 questions
    """
    dataset = GoldenDataset(dataset_path=dataset_path)
    return dataset


# Export test/demo code when module is run directly
if __name__ == "__main__":
    # Create and show dataset info
    dataset = GoldenDataset()

    print("Golden Evaluation Dataset (50 questions)")
    print("=" * 50)
    print(f"Total questions: {len(dataset.questions)}")
    print()

    # Show stratification
    for cat, count in dataset.STRATIFICATION.items():
        questions = dataset.get_questions_by_category(cat)
        print(f"  {cat}: {len(questions)}/{count}")

    print()
    # Show first few questions by category
    for cat in dataset.STRATIFICATION.keys():
        questions = dataset.get_questions_by_category(cat)
        print(f"\n--- {cat} (first 3) ---")
        for q in questions[:3]:
            print(f"  {q['id']}: {q['question'][:60]}...")
        if len(questions) > 3:
            print(f"  ... and {len(questions) - 3} more")


def golden_dataset(dataset_path="datasets/golden_dataset.json"):
    """Convenience function for creating and loading the default 50-question golden dataset.
    
    Args:
        dataset_path: Path to save/load the JSON dataset
        
    Returns:
        GoldenDataset instance with 50 questions
    """
    from src.evaluation.golden_dataset import GoldenDataset
    dataset = GoldenDataset(dataset_path=dataset_path)
    return dataset

