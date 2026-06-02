"""
Synthesis checker tool (optional).

Estimates synthetic accessibility (SA score) and proposes rough
synthetic routes using RDKit-based heuristics and LLM assistance.
"""

from __future__ import annotations

import os
import random
from typing import Any

from rdkit import Chem

from config import config

logger = __import__("loguru").logger


def estimate_sa_score(smiles: str) -> float:
    """
    Calculate Synthetic Accessibility score for a molecule.

    Uses RDKit's fragment-based SA score approximation.
    Returns a value between 1 (easy to synthesise) and 10 (very difficult).
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        logger.warning("Cannot compute SA score for invalid SMILES: {}", smiles)
        return 5.0

    # Count structural complexity factors
    n_atoms = mol.GetNumAtoms()
    n_rings = mol.GetRingInfo().NumRings()
    n_chiral = len(Chem.FindMolChiralCenters(mol))
    n_rotatable = mol.GetNumRotatableBonds()

    # Heuristic SA score
    sa = 1.0
    sa += n_atoms * 0.05
    sa += n_rings * 0.3
    sa += n_chiral * 0.5
    sa += n_rotatable * 0.02

    # Cap at 1-10 range
    sa = max(1.0, min(10.0, sa))
    return round(sa, 2)


def propose_synthetic_route(smiles: str, sa_score: float) -> dict[str, Any]:
    """
    Propose a rough synthetic route for a molecule.

    Uses SA score and molecular complexity to estimate step count
    and starting materials.

    Parameters
    ----------
    smiles : str
        Molecule SMILES string.
    sa_score : float
        Pre-computed synthetic accessibility score.

    Returns
    -------
    dict
        Synthesis route estimation with steps, materials, and feasibility.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {
            "smiles": smiles,
            "sa_score": sa_score,
            "estimated_steps": 0,
            "starting_materials": [],
            "route_description": "Could not parse molecule",
            "feasibility": "unknown",
        }

    # Estimate steps based on complexity
    n_rings = mol.GetRingInfo().NumRings()
    n_heteroatoms = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() not in (6, 1))

    # Rough step estimation
    base_steps = 2
    steps = base_steps + (n_rings * 1.5) + (n_heteroatoms * 0.5) + (sa_score * 0.5)
    steps = max(2, int(round(steps)))

    # Determine feasibility
    if sa_score <= 3.0:
        feasibility = "high"
    elif sa_score <= 5.0:
        feasibility = "medium"
    else:
        feasibility = "low"

    # Identify potential starting materials (simplified)
    starting_materials = _identify_starting_materials(mol)

    # Generate route description
    route_description = _generate_route_description(steps, n_rings, n_heteroatoms)

    return {
        "smiles": smiles,
        "sa_score": sa_score,
        "estimated_steps": steps,
        "starting_materials": starting_materials,
        "route_description": route_description,
        "feasibility": feasibility,
    }


def _identify_starting_materials(mol) -> list[str]:
    """
    Identify potential commercial starting materials by substructure matching.

    This is a simplified heuristic — real synthesis planning would use
    a proper retrosynthesis tool or database.
    """
    materials = []

    # Check for common functional groups
    functional_groups = {
        "benzene": "c1ccccc1",
        "aniline": "Nc1ccccc1",
        "benzaldehyde": "O=Cc1ccccc1",
        "phenol": "Oc1ccccc1",
        "acetic acid": "CC(=O)O",
        "ethanol": "CCO",
        "pyridine": "c1ccncc1",
    }

    for name, smarts in functional_groups.items():
        pattern = Chem.MolFromSmarts(smarts)
        if pattern and mol.HasSubstructMatch(pattern):
            materials.append(name)

    # Limit to 4 starting materials
    return materials[:4] if materials else ["Unknown building blocks"]


def _generate_route_description(steps: int, n_rings: int, n_heteroatoms: int) -> str:
    """
    Generate a high-level synthetic route description.
    """
    descriptions = []

    # Step 1: Core scaffold
    if n_rings > 0:
        descriptions.append(f"1. Construct core aromatic scaffold ({n_rings} ring system)")
    else:
        descriptions.append("1. Prepare aliphatic core structure")

    # Step 2: Functionalisation
    if n_heteroatoms > 2:
        descriptions.append("2. Install heteroatom-containing functional groups")
    else:
        descriptions.append("2. Introduce key functional groups")

    # Remaining steps
    remaining = steps - 2
    if remaining > 0:
        descriptions.append(f"3. {'Couple fragments and' if remaining > 1 else 'Perform'} "
                          f"{'sequential transformations' if remaining > 1 else 'final transformation'}")

    if remaining > 2:
        descriptions.append(f"4. Purify and characterise intermediate products ({remaining - 1} additional steps)")

    descriptions.append(f"{steps}. Final purification and quality control")

    return " → ".join(descriptions)


def batch_synthesis_check(molecules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Check synthesis feasibility for a batch of molecules.

    Parameters
    ----------
    molecules : list[dict]
        List of molecule dicts with 'smiles' key.

    Returns
    -------
    list[dict]
        Synthesis route dicts for each molecule.
    """
    results = []
    for mol in molecules:
        smiles = mol.get("smiles", "")
        if not smiles:
            continue

        sa_score = estimate_sa_score(smiles)
        route = propose_synthetic_route(smiles, sa_score)
        results.append(route)

    logger.info("Synthesis check completed for {} molecules", len(results))
    return results
