"""
Docking Evaluator Agent — Binding Affinity Prediction.

Evaluates shortlisted molecules against the selected protein target
using AutoDock Vina (or mock scoring if Vina is unavailable).

JSON Output Schema:
{
  "docking_results": [
    {
      "smiles": "...",
      "binding_affinity_kcal_mol": -8.4,
      "ligand_efficiency": 0.35,
      "pose_file": "outputs/pose_001.pdbqt",
      "key_interactions": ["H-bond with Met793", "Pi-stacking with Phe723"]
    }
  ],
  "receptor_pdb": "1M17",
  "docking_software": "AutoDock Vina 1.2.3"
}
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import config
from schemas import DockingResult, DockingEvaluatorOutput
from tools.docking import (
    check_vina_available,
    mock_docking_score,
    run_vina_docking,
    prepare_ligand_pdbqt,
)
from utils.context_manager import prepare_llm_input
from utils.ollama_client import generate_json
from utils.prompts import DOCKING_EVALUATOR_SYSTEM_PROMPT
from utils.helpers import log_json, log_error

logger = __import__("loguru").logger


class DockingEvaluatorAgent:
    """
    Evaluates shortlisted molecules by docking against the target protein.
    """

    def __init__(self, output_dir: str = "outputs") -> None:
        self.output_dir = output_dir
        self.vina_available = False

    def _check_vina(self) -> bool:
        """Check if Vina is available and cache the result."""
        self.vina_available = check_vina_available()
        if not self.vina_available:
            logger.warning("AutoDock Vina not available — using mock scoring")
        return self.vina_available

    def run(
        self,
        molecule_output: dict[str, Any],
        hypothesis_output: dict[str, Any],
        state: dict[str, Any] | None = None,
    ) -> DockingEvaluatorOutput:
        """
        Execute docking evaluation for all shortlisted molecules.

        Parameters
        ----------
        molecule_output : dict
            Validated output from the MoleculeDesignerAgent.
        hypothesis_output : dict
            Validated output from the HypothesisAgent (contains target info).
        state : dict, optional
            Compressed pipeline state.

        Returns
        -------
        DockingEvaluatorOutput
            Docking results for each molecule.
        """
        if not config.features.ENABLE_DOCKING:
            logger.info("Docking is disabled via config — returning empty results")
            return DockingEvaluatorOutput(
                docking_results=[],
                receptor_pdb="",
                docking_software="Disabled",
            )

        logger.info("Starting docking evaluation")
        self._check_vina()
        state = state or {}

        # Extract target info
        selected_target = hypothesis_output.get("selected_target", {})
        receptor_pdb = selected_target.get("pdb_id", "1M17")
        binding_residues = selected_target.get("binding_site_residues", [])

        # Extract molecules
        molecules = molecule_output.get("generated_molecules", [])
        if not molecules:
            logger.warning("No molecules to dock")
            return DockingEvaluatorOutput(
                docking_results=[],
                receptor_pdb=receptor_pdb,
                docking_software="None",
            )

        # Run docking in parallel (max 4 workers)
        docking_results = self._dock_molecules(molecules, receptor_pdb, binding_residues)

        # Build output
        output_data = {
            "docking_results": [r.model_dump() for r in docking_results],
            "receptor_pdb": receptor_pdb,
            "docking_software": "AutoDock Vina 1.2.3" if self.vina_available else "Mock (Vina unavailable)",
        }

        prepared = prepare_llm_input(output_data, DOCKING_EVALUATOR_SYSTEM_PROMPT)

        try:
            result = DockingEvaluatorOutput.model_validate(prepared)
            log_json("docking_complete", result.model_dump(), self.output_dir)
            logger.info("Docking evaluation complete: {} molecules scored", len(result.docking_results))
            return result
        except Exception as exc:
            logger.error("Docking output validation failed: {}", exc)
            log_error(exc, "docking_evaluator.run", self.output_dir)
            return self._fallback_output(docking_results, receptor_pdb)

    def _dock_molecules(
        self,
        molecules: list[dict[str, Any]],
        receptor_pdb: str,
        binding_residues: list[str],
    ) -> list[DockingResult]:
        """
        Dock each molecule against the receptor protein.

        Uses parallel execution with a thread pool for efficiency.
        """
        results = []

        def dock_single(mol_data: dict[str, Any]) -> DockingResult:
            smiles = mol_data.get("smiles", "")
            mol_weight = mol_data.get("molecular_weight", 300.0)

            if not smiles:
                logger.warning("Empty SMILES, skipping docking")
                return DockingResult(
                    smiles="",
                    binding_affinity_kcal_mol=0.0,
                )

            # Prepare ligand
            ligand_path = os.path.join(self.output_dir, "poses", f"ligand_{smiles[:20]}.pdbqt")
            os.makedirs(os.path.dirname(ligand_path), exist_ok=True)
            prepare_ligand_pdbqt(smiles, ligand_path)

            # Perform docking
            if self.vina_available:
                # Use real Vina
                score = run_vina_docking(
                    receptor_pdbqt=f"poses/{receptor_pdb}.pdbqt",
                    ligand_pdbqt=ligand_path,
                    center=(0.0, 0.0, 0.0),
                    size=(20.0, 20.0, 20.0),
                )
            else:
                # Mock docking
                score = mock_docking_score(ligand_path)

            # Calculate ligand efficiency
            affinity = score.get("binding_affinity_kcal_mol", 0.0)
            ligand_efficiency = round(affinity / max(mol_weight, 1.0) * 100, 4)

            return DockingResult(
                smiles=smiles,
                binding_affinity_kcal_mol=affinity,
                ligand_efficiency=ligand_efficiency,
                pose_file=score.get("pose_file", ""),
                key_interactions=score.get("key_interactions", []),
            )

        # Parallel docking
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(dock_single, mol) for mol in molecules]
            for future in futures:
                try:
                    result = future.result(timeout=120)
                    results.append(result)
                except Exception as exc:
                    logger.error("Docking task failed: {}", exc)

        # Sort by binding affinity (most negative = strongest binding)
        results.sort(key=lambda r: r.binding_affinity_kcal_mol)

        return results

    def _fallback_output(
        self,
        results: list[DockingResult],
        receptor_pdb: str,
    ) -> DockingEvaluatorOutput:
        """Return basic output when full docking fails."""
        logger.warning("Using fallback docking output")
        return DockingEvaluatorOutput(
            docking_results=[r.model_dump() for r in results],
            receptor_pdb=receptor_pdb,
            docking_software="Fallback (Vina unavailable)",
        )
