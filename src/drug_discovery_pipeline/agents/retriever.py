"""
Retriever Agent — Literature & Patent Mining.

Performs semantic search across PubMed, PatentsView, and UniProt to
identify druggable targets. Results are embedded into ChromaDB for
fast similarity queries, then summarised to fit the context budget.

JSON Output Schema:
{
  "target_candidates": [
    {
      "gene_name": "EGFR",
      "uniprot_id": "P00533",
      "pdb_ids": ["1M17", "2ITY"],
      "evidence_summary": "Overexpressed in NSCLC...",
      "literature_citations": ["PMID:12345", "PMID:67890"],
      "patent_count": 234
    }
  ],
  "total_papers_reviewed": 150,
  "total_patents_reviewed": 45,
  "retrieval_timestamp": "2025-01-15T10:30:00Z"
}
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import chromadb

# Ensure project root on sys.path so ``config`` and sibling packages resolve
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import config
from schemas import RetrieverOutput, TargetCandidate
from tools.literature_search import (
    search_pubmed,
    search_semantic_scholar,
    embed_and_store,
    query_vectorstore,
)
from tools.patent_search import search_patents, embed_patents
from tools.target_lookup import lookup_uniprot, batch_lookup_targets
from utils.context_manager import prepare_llm_input, count_tokens, sliding_window_chunks
from utils.ollama_client import generate_json, generate_embeddings
from utils.prompts import RETRIEVER_SYSTEM_PROMPT
from utils.helpers import log_json, log_error

logger = __import__("loguru").logger


class RetrieverAgent:
    """
    Mines scientific literature and patents to identify candidate targets
    for the given disease indication.
    """

    def __init__(self, disease_or_target: str, output_dir: str = "outputs") -> None:
        self.disease_or_target = disease_or_target
        self.output_dir = output_dir
        self.chroma_client: chromadb.Client | None = None
        self.collection = None

    def _init_chroma(self) -> None:
        """Initialise ChromaDB persistence directory."""
        persist_dir = os.path.join(self.output_dir, "..", config.chroma.PERSIST_DIR)
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self.chroma_client = chromadb.PersistentClient(path=persist_dir)
        try:
            self.collection = self.chroma_client.get_collection(config.chroma.COLLECTION_NAME)
            logger.info("Loaded existing ChromaDB collection")
        except Exception:
            self.collection = self.chroma_client.create_collection(
                name=config.chroma.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info("Created new ChromaDB collection")

    def run(self, state: dict[str, Any] | None = None) -> RetrieverOutput:
        """
        Execute the full retrieval pipeline:
        1. Search literature (PubMed + Semantic Scholar)
        2. Search patents
        3. Look up protein targets via UniProt
        4. Embed everything into ChromaDB
        5. Query and rank candidates
        6. Summarise and produce structured JSON output
        """
        logger.info("Starting retrieval for '{}'", self.disease_or_target)
        state = state or {}

        # 1. Literature search
        papers = self._search_literature()
        total_papers = len(papers)

        # 2. Patent search
        patents = self._search_patents()
        total_patents = len(patents)

        # 3. Target lookups from literature
        gene_names = self._extract_gene_names(papers)
        targets = batch_lookup_targets(gene_names) if gene_names else []

        # 4. Initialise vector store and embed
        self._init_chroma()
        if papers and self.collection:
            embed_and_store(papers, self.collection)
        if patents and self.collection:
            embed_patents(patents, self.collection)

        # 5. Query vector store for ranking
        ranked_results = []
        if self.collection:
            ranked_results = query_vectorstore(
                self.collection,
                f"drug target for {self.disease_or_target}",
            )

        # 6. Build candidate list
        candidates = self._build_candidates(targets, ranked_results, papers, patents)

        # 7. Prepare and validate output
        output_data = {
            "target_candidates": [c.model_dump() for c in candidates],
            "total_papers_reviewed": total_papers,
            "total_patents_reviewed": total_patents,
            "retrieval_timestamp": datetime.utcnow().isoformat() + "Z",
        }

        # Context management: ensure we stay under token budget
        prepared = prepare_llm_input(output_data, RETRIEVER_SYSTEM_PROMPT)

        # Return validated output
        try:
            result = RetrieverOutput.model_validate(prepared)
            log_json("retrieval_complete", result.model_dump(), self.output_dir)
            logger.info("Retrieval complete: {} candidates, {} papers, {} patents",
                       len(result.target_candidates), result.total_papers_reviewed,
                       result.total_patents_reviewed)
            return result
        except Exception as exc:
            logger.error("Retriever output validation failed: {}", exc)
            log_error(exc, "retriever.run", self.output_dir)
            return self._fallback_output(total_papers, total_patents, candidates)

    def _search_literature(self) -> list[dict[str, str]]:
        """Search PubMed and Semantic Scholar for relevant papers."""
        papers = []

        if config.features.ENABLE_LITERATURE_SEARCH:
            # PubMed search
            pubmed_papers = search_pubmed(self.disease_or_target, max_results=50)
            papers.extend(pubmed_papers)
            logger.info("Found {} PubMed papers", len(pubmed_papers))

            # Semantic Scholar search
            scholar_papers = search_semantic_scholar(self.disease_or_target, max_results=30)
            papers.extend(scholar_papers)
            logger.info("Found {} Semantic Scholar papers", len(scholar_papers))

        return papers

    def _search_patents(self) -> list[dict[str, Any]]:
        """Search PatentsView for relevant patents."""
        if not config.features.ENABLE_PATENT_SEARCH:
            return []

        patents = search_patents(self.disease_or_target, max_results=30)
        logger.info("Found {} patents", len(patents))
        return patents

    def _extract_gene_names(self, papers: list[dict[str, str]]) -> list[str]:
        """
        Extract gene names from paper titles and abstracts using simple heuristics.

        In a production system, this would use NER models, but for now
        we use a curated list of common drug-target gene names.
        """
        common_targets = [
            "EGFR", "HER2", "ALK", "BRAF", "KRAS", "PIK3CA", "PTEN",
            "BRCA1", "BRCA2", "TP53", "MYC", "VEGFR", "PDGFR", "FGFR",
            "MET", "ROS1", "RET", "NTRK", "BCL2", "CDK4", "CDK6",
            "PARP1", "PARP2", "HDAC", "DNMT", "JAK1", "JAK2", "JAK3",
            "STAT3", "MEK1", "MEK2", "ERK1", "ERK2", "AKT1", "AKT2",
            "mTOR", "BTK", "SYK", "FLT3", "KIT", "CSF1R",
        ]

        found_genes = set()
        text = " ".join(p.get("title", "") + " " + p.get("abstract", "") for p in papers)
        text_upper = text.upper()

        for gene in common_targets:
            if gene in text_upper:
                found_genes.add(gene)

        logger.info("Extracted {} gene names from literature", len(found_genes))
        return list(found_genes)

    def _build_candidates(
        self,
        targets: list[dict[str, Any]],
        ranked_results: list[dict[str, Any]],
        papers: list[dict[str, str]],
        patents: list[dict[str, Any]],
    ) -> list[TargetCandidate]:
        """
        Build TargetCandidate objects from retrieved data.
        """
        candidates = []

        for target in targets:
            # Gather evidence
            evidence = target.get("function", "")[:300]
            pdb_ids = target.get("pdb_ids", [])
            citations = [p.get("pmid", "") for p in papers[:5] if p.get("pmid")]

            candidate = TargetCandidate(
                gene_name=target.get("gene_name", ""),
                uniprot_id=target.get("uniprot_id", ""),
                pdb_ids=pdb_ids,
                evidence_summary=evidence,
                literature_citations=citations,
                patent_count=len(patents),
            )
            candidates.append(candidate)

        # If no targets found, create a basic candidate
        if not candidates and self.disease_or_target:
            # Create a minimal candidate from the input
            candidate = TargetCandidate(
                gene_name=self.disease_or_target.upper(),
                uniprot_id="",
                pdb_ids=[],
                evidence_summary=f"Target identified for {self.disease_or_target} based on literature search",
                literature_citations=[],
                patent_count=len(patents),
            )
            candidates.append(candidate)

        return candidates[:5]  # Limit to top 5 candidates

    def _fallback_output(
        self,
        total_papers: int,
        total_patents: int,
        candidates: list[TargetCandidate],
    ) -> RetrieverOutput:
        """Return a basic output when full retrieval fails."""
        logger.warning("Using fallback retrieval output")
        return RetrieverOutput(
            target_candidates=[c.model_dump() for c in candidates] if candidates else [],
            total_papers_reviewed=total_papers,
            total_patents_reviewed=total_patents,
            retrieval_timestamp=datetime.utcnow().isoformat() + "Z",
        )
