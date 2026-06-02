"""
Synthesis Evaluator Agent — Synthetic Route Proposal (OPTIONAL).

Controlled by ``config.FeatureFlags.ENABLE_CHEMICAL_SYNTHESIS``.
When enabled, proposes realistic synthetic routes for shortlisted molecules.
When disabled, returns an empty result with a skip message.

JSON Output Schema (if enabled):
{
  "synthesis_routes": [
    {
      "smiles": "...",
      "sa_score": 2.8,
      "estimated_steps": 6,
      "starting_materials": ["benzaldehyde", "aniline"],
      "route_description": "1. Reductive amination...",
      "feasibility": "high"
    }
  ],
  "synthesis_enabled": true
}
"""

from __future__ import annotations

import os
import sys
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import config
from schemas.docking import SynthesisEvaluatorOutput, SynthesisRoute
from tools.synthesis_checker import batch_synthesis_check
from utils.context_manager import prepare_llm_input
from utils.ollama_client import generate_json
from utils.prompts import SYNTHESIS_EVALUATOR_SYSTEM_PROMPT
from utils.helpers import log_json, log_error

logger = __import__("loguru").logger


class SynthesisEvaluatorAgent:
    """
    Proposes synthetic routes for shortlisted molecules.
    Entirely optional — controlled by a feature flag.
    """

    def __init__(self, output_dir: str = "outputs") -> None:
        self.output_dir = output_dir
        self.enabled = config.features.ENABLE_CHEMICAL_SYNTHESIS

    def run(
        self,
        molecule_output: dict[str, Any],
        state: dict[str, Any] | None = None,
    ) -> SynthesisEvaluatorOutput:
        """
        Evaluate synthesis feasibility for each shortlisted molecule.

        Parameters
        ----------
        molecule_output : dict
            Validated output from the MoleculeDesignerAgent.
        state : dict, optional
            Compressed pipeline state.

        Returns
        -------
        SynthesisEvaluatorOutput
            Synthesis route proposals (or skip message if disabled).
        """
        state = state or {}

        if not self.enabled:
            logger.info("Synthesis evaluation is DISABLED — skipping")
            return SynthesisEvaluatorOutput(
                synthesis_routes=[],
                synthesis_enabled=False,
                message="Chemical synthesis evaluation skipped per configuration",
            )

        logger.info("Starting synthesis evaluation")

        molecules = molecule_output.get("generated_molecules", [])
        if not molecules:
            logger.warning("No molecules available for synthesis evaluation")
            return SynthesisEvaluatorOutput(
                synthesis_routes=[],
                synthesis_enabled=True,
                message="No molecules to evaluate",
            )

        # Run batch synthesis check
        try:
            routes = batch_synthesis_check(molecules)
        except Exception as exc:
            logger.error("Synthesis check failed: {}", exc)
            log_error(exc, "synthesis_evaluator.run", self.output_dir)
            routes = []

        # Build SynthesisRoute objects
        synthesis_routes = []
        for route in routes:
            synthesis_routes.append(
                SynthesisRoute(
                    smiles=route.get("smiles", ""),
                    sa_score=route.get("sa_score", 5.0),
                    estimated_steps=route.get("estimated_steps", 0),
                    starting_materials=route.get("starting_materials", []),
                    route_description=route.get("route_description", ""),
                    feasibility=route.get("feasibility", "unknown"),
                )
            )

        output_data = {
            "synthesis_routes": [r.model_dump() for r in synthesis_routes],
            "synthesis_enabled": True,
        }

        prepared = prepare_llm_input(output_data, SYNTHESIS_EVALUATOR_SYSTEM_PROMPT)

        try:
            result = SynthesisEvaluatorOutput.model_validate(prepared)
            log_json("synthesis_complete", result.model_dump(), self.output_dir)
            logger.info("Synthesis evaluation complete: {} routes proposed", len(result.synthesis_routes))
            return result
        except Exception as exc:
            logger.error("Synthesis output validation failed: {}", exc)
            log_error(exc, "synthesis_evaluator.run", self.output_dir)
            return SynthesisEvaluatorOutput(
                synthesis_routes=[r.model_dump() for r in synthesis_routes],
                synthesis_enabled=True,
                message="Validation failed — returning raw routes",
            )
