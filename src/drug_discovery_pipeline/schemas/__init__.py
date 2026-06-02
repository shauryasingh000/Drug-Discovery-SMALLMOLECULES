"""
Pydantic schemas for strict JSON validation across all pipeline agents.

Re-exports all schema classes from sub-modules for convenient top-level access:

    from schemas import PlannerOutput, RetrieverOutput, HypothesisOutput, ...
"""

from __future__ import annotations

# ── Planner / Retriever / Hypothesis (defined inline – no sub-module needed) ──
from datetime import datetime
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

__all__ = [
    # Planner
    "PhaseStatus",
    "Phase",
    "PlannerOutput",
    # Retriever
    "TargetCandidate",
    "RetrieverOutput",
    # Hypothesis
    "SelectedTarget",
    "MechanisticHypothesis",
    "HypothesisOutput",
    # Molecule (also in schemas/molecule.py)
    "MoleculeCandidate",
    "FilteringCriteria",
    "MoleculeDesignerOutput",
    # Docking (also in schemas/docking.py)
    "DockingResult",
    "DockingEvaluatorOutput",
    # Synthesis (also in schemas/docking.py)
    "SynthesisRoute",
    "SynthesisEvaluatorOutput",
    # Report
    "ReportMetadata",
    "ReportSections",
    "ReportCompilerOutput",
]


# ─────────────────────────────────────────────────────
# Planner schemas
# ─────────────────────────────────────────────────────

class PhaseStatus(str, Enum):
    """Allowed statuses for a pipeline phase."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class Phase(BaseModel):
    """Single pipeline phase descriptor."""
    phase: str
    status: PhaseStatus
    dependencies: list[str] = Field(default_factory=list)


class PlannerOutput(BaseModel):
    """JSON output schema for the planner agent."""
    task_id: str = Field(default_factory=lambda: str(uuid4()))
    disease_or_target: str
    phases: list[Phase]
    estimated_duration_minutes: int = Field(ge=1, default=45)


# ─────────────────────────────────────────────────────
# Retriever schemas
# ─────────────────────────────────────────────────────

class TargetCandidate(BaseModel):
    """A druggable biological target discovered during retrieval."""
    gene_name: str
    uniprot_id: str
    pdb_ids: list[str] = Field(default_factory=list)
    evidence_summary: str
    literature_citations: list[str] = Field(default_factory=list)
    patent_count: int = 0


class RetrieverOutput(BaseModel):
    """JSON output schema for the retriever agent."""
    target_candidates: list[TargetCandidate]
    total_papers_reviewed: int = 0
    total_patents_reviewed: int = 0
    retrieval_timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")


# ─────────────────────────────────────────────────────
# Hypothesis schemas
# ─────────────────────────────────────────────────────

class SelectedTarget(BaseModel):
    """The primary target chosen for drug design."""
    gene_name: str
    uniprot_id: str
    pdb_id: str
    binding_site_residues: list[str] = Field(default_factory=list)


class MechanisticHypothesis(BaseModel):
    """The drug mechanism hypothesis."""
    mechanism: str
    rationale: str
    confidence_score: float = Field(ge=0.0, le=1.0, default=0.5)


class HypothesisOutput(BaseModel):
    """JSON output schema for the hypothesis agent."""
    selected_target: SelectedTarget
    hypothesis: MechanisticHypothesis
    alternative_targets: list[TargetCandidate] = Field(default_factory=list)


# ─────────────────────────────────────────────────────
# Molecule schemas  (mirrored from schemas/molecule.py)
# ─────────────────────────────────────────────────────

class MoleculeCandidate(BaseModel):
    """A single generated small-molecule drug candidate."""
    smiles: str
    molecular_weight: float
    logP: float
    qed_score: float = Field(ge=0.0, le=1.0)
    sa_score: float = Field(ge=1.0, le=10.0)
    lipinski_violations: int = Field(ge=0, le=4, default=0)
    generation_method: str = "scaffold_decoration"


class FilteringCriteria(BaseModel):
    """Filters applied during molecule shortlisting."""
    max_molecular_weight: float = 500.0
    max_logP: float = 5.0
    min_qed: float = 0.5
    max_lipinski_violations: int = 1
    max_sa_score: float = 5.0


class MoleculeDesignerOutput(BaseModel):
    """JSON output schema for the molecule designer agent."""
    generated_molecules: list[MoleculeCandidate]
    shortlisted_count: int
    filtering_criteria: FilteringCriteria


# ─────────────────────────────────────────────────────
# Docking schemas  (mirrored from schemas/docking.py)
# ─────────────────────────────────────────────────────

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


# ─────────────────────────────────────────────────────
# Synthesis schemas (optional – mirrored from schemas/docking.py)
# ─────────────────────────────────────────────────────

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


# ─────────────────────────────────────────────────────
# Report schemas
# ─────────────────────────────────────────────────────

class ReportMetadata(BaseModel):
    """Metadata attached to the final report."""
    generated_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    pipeline_version: str
    total_execution_time_minutes: float = 0.0


class ReportSections(BaseModel):
    """All major sections of the compiled report."""
    target_selection: dict[str, Any] = Field(default_factory=dict)
    molecule_design: dict[str, Any] = Field(default_factory=dict)
    docking_analysis: dict[str, Any] = Field(default_factory=dict)
    synthesis_plan: dict[str, Any] | None = None


class ReportCompilerOutput(BaseModel):
    """JSON output schema for the report compiler agent."""
    report_metadata: ReportMetadata
    executive_summary: str
    sections: ReportSections
    markdown_report_path: str
    pdf_report_path: str | None = None
