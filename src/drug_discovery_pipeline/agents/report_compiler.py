"""
Report Compiler Agent — Final Proposal Generation.

Compiles all pipeline outputs into a structured Markdown report
with executive summary, target analysis, molecule design results,
docking evaluation, and synthesis plans (if enabled).

JSON Output Schema:
{
  "report_metadata": {
    "generated_at": "2025-01-15T12:45:00Z",
    "pipeline_version": "1.0.0",
    "total_execution_time_minutes": 42
  },
  "executive_summary": "...",
  "sections": {
    "target_selection": {...},
    "molecule_design": {...},
    "docking_analysis": {...},
    "synthesis_plan": {...}  // null if disabled
  },
  "markdown_report_path": "outputs/proposal_20250115_124500.md",
  "pdf_report_path": null
}
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import config
from schemas import ReportCompilerOutput, ReportMetadata, ReportSections
from utils.context_manager import prepare_llm_input
from utils.ollama_client import generate_json
from utils.prompts import REPORT_COMPILER_SYSTEM_PROMPT
from utils.helpers import log_json, log_error, ensure_output_dirs

logger = __import__("loguru").logger


class ReportCompilerAgent:
    """
    Compiles all pipeline outputs into a final Markdown report.
    """

    def __init__(self, output_dir: str = "outputs") -> None:
        self.output_dir = output_dir
        self.dirs = ensure_output_dirs(output_dir)

    def run(
        self,
        hypothesis_output: dict[str, Any],
        molecule_output: dict[str, Any],
        docking_output: dict[str, Any],
        synthesis_output: dict[str, Any] | None,
        execution_time: float,
        state: dict[str, Any] | None = None,
    ) -> ReportCompilerOutput:
        """
        Compile the final report from all agent outputs.

        Parameters
        ----------
        hypothesis_output : dict
            Validated output from HypothesisAgent.
        molecule_output : dict
            Validated output from MoleculeDesignerAgent.
        docking_output : dict
            Validated output from DockingEvaluatorAgent.
        synthesis_output : dict, optional
            Validated output from SynthesisEvaluatorAgent (or None if disabled).
        execution_time : float
            Total pipeline execution time in minutes.
        state : dict, optional
            Compressed pipeline state.

        Returns
        -------
        ReportCompilerOutput
            Validated report output with Markdown file path.
        """
        logger.info("Starting report compilation")
        state = state or {}

        # Generate Markdown content
        md_content = self._generate_markdown(
            hypothesis_output,
            molecule_output,
            docking_output,
            synthesis_output,
            execution_time,
        )

        # Save to file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        md_filename = f"proposal_{timestamp}.md"
        md_path = os.path.join(self.dirs["reports"], md_filename)

        try:
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(md_content)
            logger.info("Markdown report saved to: {}", md_path)
        except Exception as exc:
            logger.error("Failed to save report: {}", exc)
            log_error(exc, "report_compiler.run", self.output_dir)
            # Fallback to outputs root
            md_path = os.path.join(self.output_dir, md_filename)
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(md_content)

        # Build metadata
        metadata = ReportMetadata(
            generated_at=datetime.utcnow().isoformat() + "Z",
            pipeline_version=config.pipeline_version,
            total_execution_time_minutes=round(execution_time, 1),
        )

        # Build sections
        sections = ReportSections(
            target_selection=hypothesis_output,
            molecule_design=molecule_output,
            docking_analysis=docking_output,
            synthesis_plan=synthesis_output,
        )

        # Build output
        output_data = {
            "report_metadata": metadata.model_dump(),
            "executive_summary": self._generate_summary(
                hypothesis_output, molecule_output, docking_output, synthesis_output
            ),
            "sections": sections.model_dump(),
            "markdown_report_path": md_path,
            "pdf_report_path": None,  # PDF generation would require additional tools
        }

        prepared = prepare_llm_input(output_data, REPORT_COMPILER_SYSTEM_PROMPT)

        try:
            result = ReportCompilerOutput.model_validate(prepared)
            log_json("report_compiled", result.model_dump(), self.output_dir)
            logger.info("Report compilation complete: {}", result.markdown_report_path)
            return result
        except Exception as exc:
            logger.error("Report output validation failed: {}", exc)
            log_error(exc, "report_compiler.run", self.output_dir)
            return self._fallback_output(
                metadata, sections, md_path, execution_time
            )

    def _generate_markdown(
        self,
        hypothesis: dict[str, Any],
        molecules: dict[str, Any],
        docking: dict[str, Any],
        synthesis: dict[str, Any] | None,
        execution_time: float,
    ) -> str:
        """
        Generate a comprehensive Markdown report from all outputs.
        """
        selected_target = hypothesis.get("selected_target", {})
        hypothesis_data = hypothesis.get("hypothesis", {})
        alternatives = hypothesis.get("alternative_targets", [])
        
        mol_list = molecules.get("generated_molecules", [])
        filter_criteria = molecules.get("filtering_criteria", {})
        
        dock_results = docking.get("docking_results", [])
        receptor = docking.get("receptor_pdb", "N/A")
        dock_software = docking.get("docking_software", "N/A")
        
        synthesis_data = synthesis or {}
        synthesis_enabled = synthesis_data.get("synthesis_enabled", False)
        synthesis_routes = synthesis_data.get("synthesis_routes", [])

        # Build the report
        report = []
        report.append("# Drug Discovery Project Proposal\n")
        report.append(f"**Generated:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}\n")
        report.append(f"**Pipeline Version:** {config.pipeline_version}\n")
        report.append(f"**Execution Time:** {execution_time:.1f} minutes\n")
        report.append("---\n")

        # Executive Summary
        report.append("## Executive Summary\n")
        target_gene = selected_target.get("gene_name", "Unknown")
        mechanism = hypothesis_data.get("mechanism", "No mechanism specified")
        confidence = hypothesis_data.get("confidence_score", 0.0)
        
        report.append(f"This report presents a drug discovery proposal targeting **{target_gene}**. ")
        report.append(f"The proposed mechanism is: *{mechanism}*\n")
        report.append(f"**Confidence Score:** {confidence:.2f}/1.00\n")
        report.append(f"**Molecules Generated:** {len(mol_list)}\n")
        report.append(f"**Docking Results:** {len(dock_results)}\n")
        if synthesis_enabled:
            report.append(f"**Synthesis Routes:** {len(synthesis_routes)}\n")
        report.append("\n---\n")

        # Target Selection
        report.append("## 1. Target Selection\n")
        report.append(f"**Gene:** {selected_target.get('gene_name', 'N/A')}\n")
        report.append(f"**UniProt ID:** {selected_target.get('uniprot_id', 'N/A')}\n")
        report.append(f"**PDB Structure:** {selected_target.get('pdb_id', 'N/A')}\n")
        report.append(f"**Binding Site Residues:** {', '.join(selected_target.get('binding_site_residues', ['N/A']))}\n")
        report.append(f"\n### Rationale\n{hypothesis_data.get('rationale', 'N/A')}\n")

        if alternatives:
            report.append("\n### Alternative Targets\n")
            for i, alt in enumerate(alternatives, 1):
                report.append(f"{i}. **{alt.get('gene_name', 'N/A')}** ({alt.get('uniprot_id', 'N/A')})\n")
                report.append(f"   - Patents: {alt.get('patent_count', 0)}\n")

        report.append("\n---\n")

        # Molecule Design
        report.append("## 2. Molecule Design\n")
        report.append(f"**Filtering Criteria:**\n")
        report.append(f"- Max Molecular Weight: {filter_criteria.get('max_molecular_weight', 'N/A')}\n")
        report.append(f"- Max LogP: {filter_criteria.get('max_logP', 'N/A')}\n")
        report.append(f"- Min QED Score: {filter_criteria.get('min_qed', 'N/A')}\n")
        report.append(f"- Max Lipinski Violations: {filter_criteria.get('max_lipinski_violations', 'N/A')}\n")
        report.append(f"- Max SA Score: {filter_criteria.get('max_sa_score', 'N/A')}\n")

        if mol_list:
            report.append(f"\n### Top Candidates ({len(mol_list)} molecules)\n")
            report.append("| Rank | SMILES | MW | LogP | QED | SA | Lipinski |\n")
            report.append("|------|--------|----|----|-----|----|---------|\n")
            for i, mol in enumerate(mol_list, 1):
                smiles = mol.get("smiles", "N/A")
                if len(smiles) > 30:
                    smiles = smiles[:27] + "..."
                report.append(
                    f"| {i} | {smiles} | {mol.get('molecular_weight', 'N/A')} | "
                    f"{mol.get('logP', 'N/A')} | {mol.get('qed_score', 'N/A')} | "
                    f"{mol.get('sa_score', 'N/A')} | {mol.get('lipinski_violations', 'N/A')} |\n"
                )
        
        report.append("\n---\n")

        # Docking Analysis
        report.append("## 3. Docking Analysis\n")
        report.append(f"**Receptor:** {receptor}\n")
        report.append(f"**Software:** {dock_software}\n")

        if dock_results:
            report.append(f"\n### Results ({len(dock_results)} molecules docked)\n")
            report.append("| Rank | SMILES | Affinity (kcal/mol) | Ligand Efficiency | Key Interactions |\n")
            report.append("|------|--------|-------------------|-------------------|-----------------|\n")
            for i, res in enumerate(dock_results, 1):
                smiles = res.get("smiles", "N/A")
                if len(smiles) > 30:
                    smiles = smiles[:27] + "..."
                interactions = ", ".join(res.get("key_interactions", [])) or "None reported"
                report.append(
                    f"| {i} | {smiles} | {res.get('binding_affinity_kcal_mol', 'N/A')} | "
                    f"{res.get('ligand_efficiency', 'N/A')} | {interactions} |\n"
                )
        
        report.append("\n---\n")

        # Synthesis Plan (if enabled)
        if synthesis_enabled and synthesis_routes:
            report.append("## 4. Synthesis Plan\n")
            for i, route in enumerate(synthesis_routes, 1):
                report.append(f"### Route {i}\n")
                report.append(f"- **SMILES:** {route.get('smiles', 'N/A')}\n")
                report.append(f"- **SA Score:** {route.get('sa_score', 'N/A')}\n")
                report.append(f"- **Estimated Steps:** {route.get('estimated_steps', 'N/A')}\n")
                report.append(f"- **Feasibility:** {route.get('feasibility', 'N/A')}\n")
                report.append(f"- **Starting Materials:** {', '.join(route.get('starting_materials', []))}\n")
                report.append(f"- **Route:** {route.get('route_description', 'N/A')}\n")
                report.append("\n")
        elif synthesis_enabled:
            report.append("## 4. Synthesis Plan\n")
            report.append("No synthesis routes were generated.\n")
        else:
            report.append("## 4. Synthesis Plan\n")
            report.append("*Synthesis evaluation was disabled for this run.*\n")

        report.append("\n---\n")
        report.append(f"*Report generated automatically by the Drug Discovery Pipeline v{config.pipeline_version}*\n")
        
        return "\n".join(report)

    def _generate_summary(
        self,
        hypothesis: dict[str, Any],
        molecules: dict[str, Any],
        docking: dict[str, Any],
        synthesis: dict[str, Any] | None,
    ) -> str:
        """
        Generate a concise executive summary string.
        """
        target = hypothesis.get("selected_target", {}).get("gene_name", "Unknown")
        mechanism = hypothesis.get("hypothesis", {}).get("mechanism", "No mechanism specified")
        n_molecules = len(molecules.get("generated_molecules", []))
        n_docked = len(docking.get("docking_results", []))
        
        # Find best affinity
        best_affinity = None
        if docking.get("docking_results"):
            best = min(docking["docking_results"], key=lambda x: x.get("binding_affinity_kcal_mol", 0))
            best_affinity = best.get("binding_affinity_kcal_mol")

        summary = f"Drug discovery proposal targeting {target}. {mechanism} "
        summary += f"Generated {n_molecules} candidates, docked {n_docked} molecules"
        if best_affinity is not None:
            summary += f" (best affinity: {best_affinity:.2f} kcal/mol)"
        summary += "."

        return summary

    def _fallback_output(
        self,
        metadata: ReportMetadata,
        sections: ReportSections,
        md_path: str,
        execution_time: float,
    ) -> ReportCompilerOutput:
        """Return basic output when full compilation fails."""
        logger.warning("Using fallback report output")
        return ReportCompilerOutput(
            report_metadata=metadata.model_dump(),
            executive_summary="Report generation encountered errors — see Markdown file for details",
            sections=sections.model_dump(),
            markdown_report_path=md_path,
            pdf_report_path=None,
        )
