"""
Molecule Designer Agent — De Novo Small-Molecule Generation.

Generates novel drug candidates using RDKit scaffold-based enumeration,
applies Lipinski filters and drug-likeness scoring (QED, SA), and
returns the top 5 shortlisted molecules.

JSON Output Schema:
{
  "generated_molecules": [
    {
      "smiles": "CCN(CC)CCNC(=O)c1ccc2ncnc(Nc3ccc(F)c(Cl)c3)c2c1",
      "molecular_weight": 445.9,
      "logP": 4.2,
      "qed_score": 0.72,
      "sa_score": 2.8,
      "lipinski_violations": 0,
      "generation_method": "scaffold_decoration"
    }
  ],
  "shortlisted_count": 5,
  "filtering_criteria": {...}
}
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import config
from schemas import MoleculeCandidate, MoleculeDesignerOutput, FilteringCriteria
from tools.molecule_generator import (
    compute_molecular_properties,
    generate_molecules_from_scaffold,
    filter_molecules,
    rank_molecules,
)
from utils.context_manager import prepare_llm_input, count_dict_tokens
from utils.ollama_client import generate_json
from utils.prompts import MOLECULE_DESIGNER_SYSTEM_PROMPT
from utils.helpers import log_json, log_error

logger = __import__("loguru").logger


# Known scaffolds mapped to target gene names
TARGET_SCAFFOLDS: dict[str, str] = {
    "EGFR": "c1cc2ncnc(Nc3ccc(Cl)cc3)c2c(NCCN(C)C)c1",
    "BRAF": "c1cncnc1Nc2cc(C(=O)O)ccc2",
    "ALK": "c1ccn(c1)C(=O)c2ccccc2",
    "KRAS": "c1cc2c(cc1N)nc(n2)N",
    "PARP1": "c1ccc2c(c1)nnn2C3CC3",
    "BRCA1": "c1ccc(c(c1)Cl)C(=O)N",
}

# Default scaffold when no target-specific scaffold is available
DEFAULT_SCAFFOLD = "c1ccccc1"  # benzene core


class MoleculeDesignerAgent:
    """
    Generates and filters small-molecule drug candidates for the
    selected target.
    """

    def __init__(self, output_dir: str = "outputs") -> None:
        self.output_dir = output_dir

    def run(
        self,
        hypothesis_output: dict[str, Any],
        state: dict[str, Any] | None = None,
    ) -> MoleculeDesignerOutput:
        """
        Execute the molecule design pipeline.

        Parameters
        ----------
        hypothesis_output : dict
            Validated output from the HypothesisAgent.
        state : dict, optional
            Compressed pipeline state.

        Returns
        -------
        MoleculeDesignerOutput
            Top 5 shortlisted molecules with computed properties.
        """
        logger.info("Starting molecule design")
        state = state or {}

        # Extract target info
        selected_target = hypothesis_output.get("selected_target", {})
        gene_name = selected_target.get("gene_name", "")

        # Choose scaffold
        scaffold = TARGET_SCAFFOLDS.get(gene_name.upper(), DEFAULT_SCAFFOLD)
        logger.info("Using scaffold for '{}': {}", gene_name, scaffold)

        # Generate molecules
        molecules = generate_molecules_from_scaffold(scaffold, n_candidates=20)

        if not molecules:
            logger.warning("No molecules generated from scaffold, trying alternatives")
            molecules = generate_molecules_from_scaffold(DEFAULT_SCAFFOLD, n_candidates=20)

        logger.info("Generated {} molecules from scaffold", len(molecules))

        # Apply filtering criteria
        criteria = FilteringCriteria(
            max_molecular_weight=500.0,
            max_logP=5.0,
            min_qed=0.3,
            max_lipinski_violations=2,
            max_sa_score=6.0,
        )

        filtered = filter_molecules(molecules, criteria.model_dump())
        logger.info("Filtered to {} molecules passing criteria", len(filtered))

        # Rank and shortlist top 5
        shortlisted = rank_molecules(filtered, top_n=5)

        # Build MoleculeCandidate objects
        candidates = []
        for mol in shortlisted:
            candidates.append(
                MoleculeCandidate(
                    smiles=mol["smiles"],
                    molecular_weight=mol["molecular_weight"],
                    logP=mol["logP"],
                    qed_score=mol["qed_score"],
                    sa_score=mol["sa_score"],
                    lipinski_violations=mol["lipinski_violations"],
                    generation_method=mol.get("generation_method", "scaffold_decoration"),
                )
            )

        # Build output
        output_data = {
            "generated_molecules": [c.model_dump() for c in candidates],
            "shortlisted_count": len(candidates),
            "filtering_criteria": criteria.model_dump(),
        }

        # Context budget check
        prepared = prepare_llm_input(output_data, MOLECULE_DESIGNER_SYSTEM_PROMPT)

        try:
            result = MoleculeDesignerOutput.model_validate(prepared)
            log_json("molecule_design_complete", result.model_dump(), self.output_dir)
            logger.info("Molecule design complete: {} candidates shortlisted", result.shortlisted_count)
            return result
        except Exception as exc:
            logger.error("Molecule design output validation failed: {}", exc)
            log_error(exc, "molecule_designer.run", self.output_dir)
            return self._fallback_output(candidates, criteria)

    def _fallback_output(
        self,
        candidates: list[MoleculeCandidate],
        criteria: FilteringCriteria,
    ) -> MoleculeDesignerOutput:
        """Return a basic output when full generation fails."""
        logger.warning("Using fallback molecule design output")
        return MoleculeDesignerOutput(
            generated_molecules=[c.model_dump() for c in candidates],
            shortlisted_count=len(candidates),
            filtering_criteria=criteria.model_dump(),
        )
