"""
Hypothesis Agent — Target Selection & Mechanistic Hypothesis.

Analyses retrieved target candidates, selects the most promising one,
and formulates a mechanistic hypothesis for small-molecule drug design.

JSON Output Schema:
{
  "selected_target": {
    "gene_name": "EGFR",
    "uniprot_id": "P00533",
    "pdb_id": "1M17",
    "binding_site_residues": ["L718", "V726", "A743"]
  },
  "hypothesis": {
    "mechanism": "Inhibition of ATP binding site prevents autophosphorylation...",
    "rationale": "Based on evidence from 15 clinical studies...",
    "confidence_score": 0.87
  },
  "alternative_targets": [...]
}
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import config
from schemas import (
    HypothesisOutput,
    SelectedTarget,
    MechanisticHypothesis,
    TargetCandidate,
)
from tools.target_lookup import lookup_uniprot, fetch_pdb_metadata
from utils.context_manager import prepare_llm_input, count_dict_tokens
from utils.ollama_client import generate_json
from utils.prompts import HYPOTHESIS_SYSTEM_PROMPT
from utils.helpers import log_json, log_error

logger = __import__("loguru").logger


class HypothesisAgent:
    """
    Selects the best drug target and generates a mechanistic hypothesis.
    """

    def __init__(self, output_dir: str = "outputs") -> None:
        self.output_dir = output_dir

    def run(
        self,
        retrieval_output: dict[str, Any],
        state: dict[str, Any] | None = None,
    ) -> HypothesisOutput:
        """
        Analyse retrieval results and produce a target hypothesis.

        Parameters
        ----------
        retrieval_output : dict
            Validated output from the RetrieverAgent.
        state : dict, optional
            Compressed pipeline state from previous agents.

        Returns
        -------
        HypothesisOutput
            Validated hypothesis with selected target and alternatives.
        """
        logger.info("Starting hypothesis generation")
        state = state or {}

        # Extract target candidates
        candidates = retrieval_output.get("target_candidates", [])
        if not candidates:
            logger.error("No target candidates available for hypothesis generation")
            return self._fallback_hypothesis()

        # Rank candidates by evidence strength
        ranked = self._rank_candidates(candidates)
        primary = ranked[0]

        # Select the primary target
        gene_name = primary.get("gene_name", "")
        uniprot_id = primary.get("uniprot_id", "")
        pdb_ids = primary.get("pdb_ids", [])

        # Look up additional target details
        target_details = {}
        if gene_name:
            target_details = lookup_uniprot(gene_name)

        # Select a PDB ID for the binding site
        pdb_id = pdb_ids[0] if pdb_ids else ""
        binding_site_residues = []

        if pdb_id:
            pdb_meta = fetch_pdb_metadata(pdb_id)
            binding_site_residues = pdb_meta.get("binding_site_residues", [])

        # If no binding site residues found, use common ones for the gene
        if not binding_site_residues and gene_name:
            binding_site_residues = self._get_common_binding_residues(gene_name)

        # Build the selected target
        selected_target = SelectedTarget(
            gene_name=gene_name,
            uniprot_id=uniprot_id or target_details.get("uniprot_id", ""),
            pdb_id=pdb_id or target_details.get("pdb_ids", [""])[0],
            binding_site_residues=binding_site_residues,
        )

        # Generate the mechanistic hypothesis via LLM
        hypothesis = self._generate_hypothesis(selected_target, primary, state)

        # Build alternative targets list
        alternatives = []
        for alt in ranked[1:4]:  # Top 3 alternatives
            alternatives.append(
                TargetCandidate(
                    gene_name=alt.get("gene_name", ""),
                    uniprot_id=alt.get("uniprot_id", ""),
                    pdb_ids=alt.get("pdb_ids", []),
                    evidence_summary=alt.get("evidence_summary", ""),
                    literature_citations=alt.get("literature_citations", []),
                    patent_count=alt.get("patent_count", 0),
                )
            )

        # Build output
        output_data = {
            "selected_target": selected_target.model_dump(),
            "hypothesis": hypothesis.model_dump(),
            "alternative_targets": [a.model_dump() for a in alternatives],
        }

        # Validate context budget
        prepared = prepare_llm_input(output_data, HYPOTHESIS_SYSTEM_PROMPT)

        try:
            result = HypothesisOutput.model_validate(prepared)
            log_json("hypothesis_generated", result.model_dump(), self.output_dir)
            logger.info("Hypothesis generated for target '{}' (confidence: {})",
                       result.selected_target.gene_name,
                       result.hypothesis.confidence_score)
            return result
        except Exception as exc:
            logger.error("Hypothesis validation failed: {}", exc)
            log_error(exc, "hypothesis.run", self.output_dir)
            return self._fallback_hypothesis(selected_target)

    def _rank_candidates(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Rank target candidates by evidence strength.

        Criteria:
        - Number of literature citations (higher = better)
        - Number of patents (higher = more validated)
        - Presence of PDB structures (essential for docking)
        - Evidence summary length (longer = more studied)
        """
        def score(c: dict[str, Any]) -> float:
            citations = len(c.get("literature_citations", []))
            patents = c.get("patent_count", 0)
            has_pdb = 1.0 if c.get("pdb_ids") else 0.0
            evidence_len = len(c.get("evidence_summary", ""))

            # Weighted scoring
            return (citations * 0.3) + (patents * 0.001) + (has_pdb * 3.0) + (evidence_len * 0.001)

        return sorted(candidates, key=score, reverse=True)

    def _generate_hypothesis(
        self,
        selected_target: SelectedTarget,
        candidate: dict[str, Any],
        state: dict[str, Any],
    ) -> MechanisticHypothesis:
        """
        Generate a mechanistic hypothesis using the LLM.
        """
        gene_name = selected_target.gene_name
        pdb_id = selected_target.pdb_id
        evidence = candidate.get("evidence_summary", "")
        binding_residues = selected_target.binding_site_residues

        prompt = f"""
Formulate a drug discovery hypothesis for the following target:

**Gene/Target:** {gene_name}
**PDB ID:** {pdb_id or "N/A"}
**Binding Site Residues:** {', '.join(binding_residues) if binding_residues else 'Unknown'}
**Evidence Summary:** {evidence}

Provide:
1. A clear mechanism of action for a small-molecule inhibitor
2. Scientific rationale based on available evidence
3. A confidence score (0.0 to 1.0) based on the strength of evidence
"""

        try:
            hypothesis_data = generate_json(
                prompt=prompt,
                system_prompt=HYPOTHESIS_SYSTEM_PROMPT,
                schema=MechanisticHypothesis,
            )
            return MechanisticHypothesis.model_validate(hypothesis_data)
        except Exception as exc:
            logger.warning("LLM hypothesis generation failed, using default: {}", exc)
            return self._default_hypothesis(gene_name, evidence)

    def _default_hypothesis(self, gene_name: str, evidence: str) -> MechanisticHypothesis:
        """
        Return a default hypothesis when LLM generation fails.
        """
        return MechanisticHypothesis(
            mechanism=f"Inhibition of {gene_name} protein function through small-molecule binding to the active site",
            rationale=f"Based on available evidence: {evidence[:200] if evidence else 'Literature supports this target as a promising candidate'}",
            confidence_score=0.5,
        )

    def _get_common_binding_residues(self, gene_name: str) -> list[str]:
        """
        Return known binding site residues for common drug targets.
        """
        # Common kinase binding residues (illustrative)
        known_residues = {
            "EGFR": ["L718", "V726", "A743", "T790", "M793", "L844", "D855"],
            "BRAF": ["G464", "V471", "A481", "L514", "T529", "W531", "F583"],
            "ALK": ["L1196", "G1202", "S1206", "L1255", "D1270"],
            "KRAS": ["G12", "G13", "Q61", "Y64", "Y96", "Y157"],
            "BRCA1": ["C61", "C64", "H18", "H36", "E19"],
            "PARP1": ["G863", "Y889", "Y896", "R878", "S904"],
        }
        return known_residues.get(gene_name.upper(), [])

    def _fallback_hypothesis(self, selected_target: SelectedTarget | None = None) -> HypothesisOutput:
        """
        Return a basic fallback hypothesis when full generation fails.
        """
        if selected_target is None:
            selected_target = SelectedTarget(
                gene_name="UNKNOWN",
                uniprot_id="",
                pdb_id="",
                binding_site_residues=[],
            )

        return HypothesisOutput(
            selected_target=selected_target,
            hypothesis=self._default_hypothesis(selected_target.gene_name, ""),
            alternative_targets=[],
        )
