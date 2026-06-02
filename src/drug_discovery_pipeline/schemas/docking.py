"""
Docking-specific Pydantic schemas.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class DockingResult(BaseModel):
    """Result of a single docking simulation."""
    smiles: str
    binding_affinity_kcal_mol: float
    ligand_efficiency: float = 0.0
    pose_file: str = ""
    key_interactions: list[str] = Field(default_factory=list)


class DockingEvaluatorOutput(BaseModel):
    """JSON output schema for the docking evaluator agent."""
    docking_results: list[DockingResult]
    receptor_pdb: str
    docking_software: str = "AutoDock Vina 1.2.3"


class SynthesisRoute(BaseModel):
    """Proposed synthetic route for a molecule."""
    smiles: str
    sa_score: float
    estimated_steps: int
    starting_materials: list[str] = Field(default_factory=list)
    route_description: str
    feasibility: str  # "high", "medium", "low"


class SynthesisEvaluatorOutput(BaseModel):
    """JSON output schema for the synthesis evaluator agent."""
    synthesis_routes: list[SynthesisRoute] = Field(default_factory=list)
    synthesis_enabled: bool = False
    message: str = ""
