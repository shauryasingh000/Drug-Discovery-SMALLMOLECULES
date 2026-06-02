"""
Molecule-specific Pydantic schemas.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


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
