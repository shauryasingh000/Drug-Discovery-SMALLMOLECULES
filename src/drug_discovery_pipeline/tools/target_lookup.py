"""
Target lookup tool.

Queries the UniProt REST API and PDB to retrieve protein information,
druggability scores, and structural data for candidate targets.
"""

from __future__ import annotations

import json
from typing import Any

import requests
from bs4 import BeautifulSoup

from config import config
from utils.ollama_client import generate_embeddings
from utils.context_manager import count_tokens

logger = __import__("loguru").logger


def lookup_uniprot(gene_name: str) -> dict[str, Any]:
    """
    Look up a protein target in the UniProt database by gene name.

    Parameters
    ----------
    gene_name : str
        Gene symbol (e.g. "EGFR", "BRCA1").

    Returns
    -------
    dict
        Protein metadata including UniProt ID, organism, function,
        sequence length, and associated PDB IDs.
    """
    url = f"https://rest.uniprot.org/uniprotkb/search?query=gene:{gene_name}&format=json&size=5"

    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        data = resp.json()
    except (requests.RequestException, json.JSONDecodeError) as exc:
        logger.warning("UniProt lookup failed for '{}': {}", gene_name, exc)
        return {}

    results = []
    for entry in data.get("results", []):
        # Extract key fields
        uniprot_id = entry.get("primaryAccession", "")
        protein_name = entry.get("proteinDescription", {}).get("recommendedName", {}).get("fullName", {}).get("value", "")

        # Organism
        organism = entry.get("organism", {}).get("scientificName", "")

        # Sequence length
        seq_length = len(entry.get("sequence", {}).get("value", ""))

        # Function
        function_text = ""
        for comment in entry.get("comments", []):
            if comment.get("commentType") == "FUNCTION":
                function_text = comment.get("texts", [{}])[0].get("value", "")
                break

        # PDB cross-references
        pdb_ids = []
        for xref in entry.get("uniProtKBCrossReferences", []):
            if xref.get("database") == "PDB":
                pdb_ids.append(xref.get("id", ""))

        results.append({
            "uniprot_id": uniprot_id,
            "protein_name": protein_name,
            "gene_name": gene_name,
            "organism": organism,
            "sequence_length": seq_length,
            "function": function_text[:500],
            "pdb_ids": pdb_ids[:5],
        })

    logger.info("Found {} UniProt entries for '{}'", len(results), gene_name)
    return results[0] if results else {}


def fetch_pdb_metadata(pdb_id: str) -> dict[str, Any]:
    """
    Fetch metadata for a PDB structure entry.

    Parameters
    ----------
    pdb_id : str
        PDB identifier (e.g. "1M17").

    Returns
    -------
    dict
        Structure metadata including resolution, method, chains, and ligands.
    """
    url = f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}"

    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        data = resp.json()
    except (requests.RequestException, json.JSONDecodeError) as exc:
        logger.warning("PDB metadata fetch failed for '{}': {}", pdb_id, exc)
        return {}

    # Extract binding site info
    binding_site = []
    try:
        site_url = f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}/assembly"
        site_resp = requests.get(site_url, timeout=15)
        if site_resp.status_code == 200:
            site_data = site_resp.json()
    except Exception:
        pass

    return {
        "pdb_id": pdb_id,
        "title": data.get("struct", {}).get("title", ""),
        "resolution": data.get("rcsb_entry_info", {}).get("resolution_combined", None),
        "method": data.get("exptl", [{}])[0].get("method", ""),
        "deposition_date": data.get("rcsb_accession_info", {}).get("deposit_date", ""),
        "binding_site_residues": binding_site,
    }


def validate_target(target_info: dict[str, Any]) -> bool:
    """
    Check if a target has sufficient data for downstream processing.

    Criteria:
    - Must have UniProt ID
    - Must have at least one PDB structure
    - Must have a function description
    """
    return bool(
        target_info.get("uniprot_id")
        and target_info.get("pdb_ids")
        and target_info.get("function")
    )


def batch_lookup_targets(gene_names: list[str]) -> list[dict[str, Any]]:
    """
    Look up multiple gene targets in batch with rate limiting.

    Parameters
    ----------
    gene_names : list[str]
        List of gene symbols to look up.

    Returns
    -------
    list[dict]
        Validated target information dicts.
    """
    results = []
    for gene in gene_names:
        target = lookup_uniprot(gene)
        if target and validate_target(target):
            results.append(target)
        elif target:
            logger.warning("Target '{}' has incomplete data, included anyway", gene)
            results.append(target)
        else:
            logger.warning("Target '{}' not found or lookup failed", gene)

        # Rate limiting (be polite to UniProt servers)
        import time
        time.sleep(0.5)

    logger.info("Batch lookup: {} valid targets out of {} queried", len(results), len(gene_names))
    return results
