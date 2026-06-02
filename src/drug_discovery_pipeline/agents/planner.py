"""
Planner Agent — Pipeline Orchestrator.

Generates a structured execution plan for the drug discovery pipeline,
manages phase dependencies, and tracks state compression between agents.

JSON Output Schema:
{
  "task_id": "uuid",
  "disease_or_target": "string",
  "phases": [
    {"phase": "retrieval", "status": "pending", "dependencies": []},
    {"phase": "hypothesis", "status": "pending", "dependencies": ["retrieval"]},
    {"phase": "molecule_design", "status": "pending", "dependencies": ["hypothesis"]},
    {"phase": "docking", "status": "pending", "dependencies": ["molecule_design"]},
    {"phase": "synthesis", "status": "skipped", "dependencies": ["molecule_design"]},
    {"phase": "report", "status": "pending", "dependencies": ["docking"]}
  ],
  "estimated_duration_minutes": 45
}
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from config import config
from schemas import PlannerOutput, Phase, PhaseStatus
from utils.context_manager import prepare_llm_input, count_dict_tokens
from utils.ollama_client import generate_json
from utils.prompts import PLANNER_SYSTEM_PROMPT
from utils.helpers import log_json, log_error, setup_logging

logger = __import__("loguru").logger


class PlannerAgent:
    """
    Orchestrates the drug discovery pipeline by generating a structured plan
    and managing execution flow through all phases.
    """

    def __init__(self, disease_or_target: str, output_dir: str = "outputs") -> None:
        """
        Initialise the planner with the target disease or biological target.

        Parameters
        ----------
        disease_or_target : str
            The disease indication or gene name to investigate.
        output_dir : str
            Directory for pipeline logs and outputs.
        """
        self.disease_or_target = disease_or_target
        self.output_dir = output_dir
        self.task_id = str(uuid4())
        self.start_time: float = 0.0
        self.phases: dict[str, PhaseStatus] = {}
        self.compressed_state: dict[str, Any] = {}

        # Setup logging
        setup_logging(output_dir)

    def generate_plan(self) -> PlannerOutput:
        """
        Generate a structured execution plan using the LLM.

        Returns
        -------
        PlannerOutput
            Validated plan object with phases and dependencies.
        """
        logger.info("Generating execution plan for '{}'", self.disease_or_target)

        # Build the planning prompt
        synthesis_status = "enabled" if config.features.ENABLE_CHEMICAL_SYNTHESIS else "disabled"
        docking_status = "enabled" if config.features.ENABLE_DOCKING else "disabled"

        prompt = f"""
Generate a drug discovery pipeline plan for the following indication:

**Target/Disease:** {self.disease_or_target}
**Task ID:** {self.task_id}
**Chemical Synthesis:** {synthesis_status}
**Molecular Docking:** {docking_status}
**Patent Search:** {"enabled" if config.features.ENABLE_PATENT_SEARCH else "disabled"}
**Literature Search:** {"enabled" if config.features.ENABLE_LITERATURE_SEARCH else "disabled"}

Create a phase-by-phase execution plan with dependencies and time estimates.
Each phase should have a clear status (pending/running/completed/failed/skipped).

Consider the following phases in order:
1. Literature and patent retrieval
2. Target hypothesis formulation
3. Molecule generation and filtering
4. Molecular docking evaluation
5. {"Synthesis route proposal" if synthesis_status == "enabled" else "Synthesis (skipped)"}
6. Report compilation

Provide realistic time estimates based on the computational complexity of each phase.
"""

        try:
            # Prepare input with context management
            input_data = {"disease_or_target": self.disease_or_target, "task_id": self.task_id}
            prepared_input = prepare_llm_input(input_data, PLANNER_SYSTEM_PROMPT)

            # Generate plan via LLM
            plan_data = generate_json(
                prompt=prompt,
                system_prompt=PLANNER_SYSTEM_PROMPT,
                schema=PlannerOutput,
            )

            # Validate and create output object
            plan_output = PlannerOutput.model_validate(plan_data)
            logger.info("Plan generated successfully with {} phases", len(plan_output.phases))

            # Log the plan
            log_json("plan_generated", plan_output.model_dump(), self.output_dir)

            # Initialise phase tracking
            for phase in plan_output.phases:
                self.phases[phase.phase] = phase.status
                if phase.status == PhaseStatus.PENDING:
                    logger.info("Phase '{}' is pending (deps: {})", phase.phase, phase.dependencies)

            self.compressed_state = {
                "task_id": self.task_id,
                "disease_or_target": self.disease_or_target,
                "plan": plan_output.model_dump(),
                "start_time": time.time(),
            }

            return plan_output

        except Exception as exc:
            logger.error("Plan generation failed: {}", exc)
            log_error(exc, "planner.generate_plan", self.output_dir)

            # Return a basic fallback plan
            return self._create_fallback_plan()

    def _create_fallback_plan(self) -> PlannerOutput:
        """Create a basic fallback plan when LLM generation fails."""
        phases = [
            Phase(phase="retrieval", status=PhaseStatus.PENDING, dependencies=[]),
            Phase(phase="hypothesis", status=PhaseStatus.PENDING, dependencies=["retrieval"]),
            Phase(phase="molecule_design", status=PhaseStatus.PENDING, dependencies=["hypothesis"]),
            Phase(phase="docking", status=PhaseStatus.PENDING if config.features.ENABLE_DOCKING else PhaseStatus.SKIPPED, dependencies=["molecule_design"]),
            Phase(phase="synthesis", status=PhaseStatus.PENDING if config.features.ENABLE_CHEMICAL_SYNTHESIS else PhaseStatus.SKIPPED, dependencies=["molecule_design"]),
            Phase(phase="report", status=PhaseStatus.PENDING, dependencies=["docking", "synthesis"]),
        ]

        return PlannerOutput(
            task_id=self.task_id,
            disease_or_target=self.disease_or_target,
            phases=phases,
            estimated_duration_minutes=45,
        )

    def update_phase_status(self, phase_name: str, status: PhaseStatus) -> None:
        """
        Update the status of a pipeline phase.

        Parameters
        ----------
        phase_name : str
            Name of the phase to update.
        status : PhaseStatus
            New status for the phase.
        """
        if phase_name in self.phases:
            old_status = self.phases[phase_name]
            self.phases[phase_name] = status
            logger.info("Phase '{}' status changed: {} → {}", phase_name, old_status.value, status.value)

            log_json(
                "phase_status_updated",
                {"phase": phase_name, "old_status": old_status.value, "new_status": status.value},
                self.output_dir,
            )
        else:
            logger.warning("Unknown phase '{}'", phase_name)

    def get_compressed_state(self) -> dict[str, Any]:
        """
        Return a compressed state dict for passing between agents.

        Keeps only essential fields to minimise context usage.
        """
        elapsed = time.time() - self.start_time if self.start_time else 0
        self.compressed_state["elapsed_minutes"] = round(elapsed / 60, 1)
        self.compressed_state["phases"] = {k: v.value for k, v in self.phases.items()}
        return self.compressed_state

    def get_execution_summary(self) -> dict[str, Any]:
        """
        Return a summary of pipeline execution progress.
        """
        elapsed = time.time() - self.start_time if self.start_time else 0
        return {
            "task_id": self.task_id,
            "disease_or_target": self.disease_or_target,
            "elapsed_minutes": round(elapsed / 60, 1),
            "phase_statuses": {k: v.value for k, v in self.phases.items()},
            "completion_percentage": self._calculate_completion(),
        }

    def _calculate_completion(self) -> float:
        """Calculate overall pipeline completion percentage."""
        if not self.phases:
            return 0.0

        completed = sum(1 for status in self.phases.values() if status == PhaseStatus.COMPLETED)
        total = len(self.phases)
        return round((completed / total) * 100, 1)
