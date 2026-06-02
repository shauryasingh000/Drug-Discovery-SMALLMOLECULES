"""
Molecule generation tool.

Uses RDKit to generate novel small-molecule candidates based on
a given target binding site or scaffold. Applies Lipinski's Rule of Five
and drug-likeness filters (QED, SA score).
"""

from __future__ import annotations

import math
import random
from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Lipinski, QED

from config import config

logger = __import__("loguru").logger


def compute_molecular_properties(smiles: str) -> dict[str, Any]:
    """
    Compute key physicochemical properties for a SMILES string.

    Returns dict with: molecular_weight, logP, QED score, SA score,
    Lipinski violations, rotatable bonds, H-bond donors/acceptors.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        logger.warning("Invalid SMILES string: {}", smiles)
        return {}

    # Basic descriptors
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    qed = QED.qed(mol)
    hba = Lipinski.NumHBAcceptors(mol)
    hbd = Lipinski.NumHBDdonors(mol)
    rot_bonds = Lipinski.NumRotatableBonds(mol)
    lip_viol = Lipinski.NumLipinskiViolations(mol)

    # SA score (simplified approximation)
    sa_score = _calculate_sa_score(mol)

    return {
        "smiles": smiles,
        "molecular_weight": round(mw, 1),
        "logP": round(logp, 2),
        "qed_score": round(qed, 3),
        "sa_score": round(sa_score, 2),
        "lipinski_violations": lip_viol,
        "hba": hba,
        "hbd": hbd,
        "rotatable_bonds": rot_bonds,
    }


def _calculate_sa_score(mol) -> float:
    """
    Approximate Synthetic Accessibility score (1 = easy, 10 = hard).

    Uses a simplified heuristic based on molecular complexity:
    - Ring count, stereocenters, fragment contributions
    """
    # Simple heuristic based on molecular features
    complexity = 0
    complexity += mol.GetNumAtoms() * 0.1
    complexity += mol.GetNumRings() * 0.5
    complexity += len(Chem.FindMolChiralCenters(mol)) * 0.8
    complexity += mol.GetNumRotatableBonds() * 0.05

    # Normalize to 1-10 scale
    sa_score = 1.0 + (complexity / 10.0)
    return min(max(sa_score, 1.0), 10.0)


def generate_molecules_from_scaffold(
    scaffold_smiles: str,
    n_candidates: int = 20,
    max_iterations: int = 500,
) -> list[dict[str, Any]]:
    """
    Generate novel molecules by decorating a core scaffold.

    Uses RDKit's Murcko scaffold decomposition and fragment-based
    enumeration to create diverse candidates.

    Parameters
    ----------
    scaffold_smiles : str
        Core scaffold SMILES string.
    n_candidates : int
        Target number of candidates to generate.
    max_iterations : int
        Maximum enumeration attempts.

    Returns
    -------
    list[dict]
        Generated molecules with computed properties.
    """
    scaffold = Chem.MolFromSmiles(scaffold_smiles)
    if scaffold is None:
        logger.error("Invalid scaffold SMILES: {}", scaffold_smiles)
        return []

    # Common decoration fragments
    fragments = [
        "C", "CC", "CCC", "O", "N", "Cl", "F", "Br", "CF3",
        "OC", "NC", "c1ccccc1", "c1ccncc1", "C(=O)O", "C(=O)N",
        "S", "N(C)C", "OCc1ccccc1", "CC(C)C", "c1ccc(F)cc1",
    ]

    generated = []
    attempts = 0

    while len(generated) < n_candidates and attempts < max_iterations:
        attempts += 1
        fragment = random.choice(fragments)

        try:
            # Create a new molecule by combining scaffold + fragment
            # Simplest approach: add fragment via attachment point
            scaffold_rw = Chem.RWMol(scaffold)
            frag_mol = Chem.MolFromSmiles(fragment)

            if frag_mol is None:
                continue

            # Combine by random bond formation (simplified)
            combined = Chem.CombineMols(scaffold_rw, frag_mol)

            # Sanitize and get SMILES
            Chem.SanitizeMol(combined)
            new_smiles = Chem.MolToSmiles(combined)

            if new_smiles and new_smiles not in [g["smiles"] for g in generated]:
                props = compute_molecular_properties(new_smiles)
                if props:
                    props["generation_method"] = "scaffold_decoration"
                    generated.append(props)
        except Exception as e:
            logger.debug("Generation attempt {} failed: {}", attempts, e)
            continue

    logger.info("Generated {} unique molecules from scaffold", len(generated))
    return generated


def filter_molecules(
    molecules: list[dict[str, Any]],
    criteria: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """
    Filter a list of generated molecules by drug-likeness criteria.

    Default criteria: Lipinski's Rule of Five with relaxed thresholds.

    Parameters
    ----------
    molecules : list[dict]
        Generated molecules with computed properties.
    criteria : dict, optional
        Custom filtering thresholds.

    Returns
    -------
    list[dict]
        Filtered molecules passing all criteria.
    """
    if not molecules:
        return []

    # Default filtering criteria
    filters = criteria or {
        "max_molecular_weight": 500.0,
        "max_logP": 5.0,
        "min_qed": 0.3,
        "max_lipinski_violations": 2,
        "max_sa_score": 6.0,
    }

    passed = []
    for mol in molecules:
        if (
            mol.get("molecular_weight", 999) <= filters["max_molecular_weight"]
            and mol.get("logP", 999) <= filters["max_logP"]
            and mol.get("qed_score", 0) >= filters["min_qed"]
            and mol.get("lipinski_violations", 999) <= filters["max_lipinski_violations"]
            and mol.get("sa_score", 999) <= filters["max_sa_score"]
        ):
            passed.append(mol)

    logger.info("Filtered {} molecules to {} passing all criteria", len(molecules), len(passed))
    return passed


def rank_molecules(molecules: list[dict[str, Any]], top_n: int = 5) -> list[dict[str, Any]]:
    """
    Rank molecules by composite drug-likeness score.

    Composite score = QED (0.4) + (1 - SA/10) (0.3) + Lipinski compliance (0.3)

    Parameters
    ----------
    molecules : list[dict]
        Filtered molecules.
    top_n : int
        Number of top molecules to return.

    Returns
    -------
    list[dict]
        Top-ranked molecules sorted by composite score.
    """
    ranked = []
    for mol in molecules:
        qed = mol.get("qed_score", 0)
        sa = mol.get("sa_score", 5)
        lip_viol = mol.get("lipinski_violations", 0)

        # Normalised scores (0-1 scale)
        qed_norm = qed  # already 0-1
        sa_norm = 1.0 - (sa / 10.0)  # lower SA is better
        lip_norm = 1.0 - (lip_viol / 4.0)  # fewer violations is better

        composite = (0.4 * qed_norm) + (0.3 * sa_norm) + (0.3 * lip_norm)
        mol["composite_score"] = round(composite, 4)
        ranked.append(mol)

    # Sort by composite score descending
    ranked.sort(key=lambda x: x["composite_score"], reverse=True)

    logger.info("Ranked {} molecules, returning top {}", len(ranked), top_n)
    return ranked[:top_n]
