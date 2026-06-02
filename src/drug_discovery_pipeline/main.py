"""
Drug Discovery Pipeline — Main Entrypoint.

Usage:
    python main.py --target "NSCLC"
    python main.py --target "EGFR" --synthesis
    python main.py --target "Alzheimer" --no-docking

Options:
    --target          Disease indication or biological target (required)
    --synthesis       Enable chemical synthesis evaluation
    --no-docking      Disable molecular docking
    --no-patents      Disable patent search
    --model           Override LLM model (default: qwen2.5:32b)
    --output          Output directory (default: outputs)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Add project root to path so all imports resolve from the pipeline directory
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from config import config, FeatureFlags, ModelConfig, PipelineConfig
from utils.helpers import setup_logging, ensure_output_dirs

logger = __import__("loguru").logger


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Drug Discovery Pipeline — Hypothesis to Report",
    )
    parser.add_argument(
        "--target",
        type=str,
        required=True,
        help="Disease indication or biological target (e.g. 'NSCLC', 'EGFR', 'Alzheimer')",
    )
    parser.add_argument(
        "--synthesis",
        action="store_true",
        default=False,
        help="Enable chemical synthesis evaluation (default: disabled)",
    )
    parser.add_argument(
        "--no-docking",
        action="store_true",
        default=False,
        help="Disable molecular docking",
    )
    parser.add_argument(
        "--no-patents",
        action="store_true",
        default=False,
        help="Disable patent search",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override LLM model name (default: qwen2.5:32b)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs",
        help="Output directory (default: outputs)",
    )
    return parser.parse_args()


def apply_cli_overrides(args: argparse.Namespace) -> None:
    """
    Update the global config object based on CLI arguments.

    Note: since config dataclasses are frozen, we rebuild and swap
    the module-level reference.
    """
    import config as cfg

    features = FeatureFlags(
        ENABLE_CHEMICAL_SYNTHESIS=args.synthesis,
        ENABLE_DOCKING=not args.no_docking,
        ENABLE_PATENT_SEARCH=not args.no_patents,
        STRICT_JSON_MODE=cfg.FeatureFlags.STRICT_JSON_MODE,
        ENABLE_LITERATURE_SEARCH=cfg.FeatureFlags.ENABLE_LITERATURE_SEARCH,
        USE_MOCK_DOCKING=cfg.FeatureFlags.USE_MOCK_DOCKING,
    )

    model = cfg.ModelConfig
    if args.model:
        model = ModelConfig(LLM_MODEL=args.model)

    cfg.config = PipelineConfig(
        ollama=cfg.OllamaConfig,
        model=model,
        features=features,
        chroma=cfg.ChromaDBConfig,
        output_dir=args.output,
        log_dir=args.output,
    )


def run_pipeline(target: str, output_dir: str) -> dict:
    """
    Execute the full drug discovery pipeline end-to-end.

    Parameters
    ----------
    target : str
        Disease indication or biological target.
    output_dir : str
        Directory for pipeline outputs and logs.

    Returns
    -------
    dict
        Final report compiler output (validated JSON).
    """
    start_time = time.time()

    # ── 0. Setup ──────────────────────────────────────────
    setup_logging(output_dir)
    ensure_output_dirs(output_dir)
    logger.info("=" * 60)
    logger.info("Drug Discovery Pipeline v{} starting", config.pipeline_version)
    logger.info("Target: {}", target)
    logger.info("Synthesis: {}", "ENABLED" if config.features.ENABLE_CHEMICAL_SYNTHESIS else "DISABLED")
    logger.info("Docking: {}", "ENABLED" if config.features.ENABLE_DOCKING else "DISABLED")
    logger.info("Patents: {}", "ENABLED" if config.features.ENABLE_PATENT_SEARCH else "DISABLED")
    logger.info("=" * 60)

    # ── 1. Planner ────────────────────────────────────────
    from agents.planner import PlannerAgent
    planner = PlannerAgent(target, output_dir)
    plan = planner.generate_plan()
    planner.update_phase_status("retrieval", "running")
    logger.info("Plan generated: task_id={}, {} phases", plan.task_id, len(plan.phases))

    # ── 2. Retriever ──────────────────────────────────────
    from agents.retriever import RetrieverAgent
    retriever = RetrieverAgent(target, output_dir)
    retrieval_result = retriever.run(state=planner.get_compressed_state())
    planner.update_phase_status("retrieval", "completed")
    planner.update_phase_status("hypothesis", "running")

    # ── 3. Hypothesis ─────────────────────────────────────
    from agents.hypothesis import HypothesisAgent
    hypothesis_agent = HypothesisAgent(output_dir)
    hypothesis_result = hypothesis_agent.run(
        retrieval_output=retrieval_result.model_dump(),
        state=planner.get_compressed_state(),
    )
    planner.update_phase_status("hypothesis", "completed")
    planner.update_phase_status("molecule_design", "running")

    # ── 4. Molecule Designer ──────────────────────────────
    from agents.molecule_designer import MoleculeDesignerAgent
    designer = MoleculeDesignerAgent(output_dir)
    molecule_result = designer.run(
        hypothesis_output=hypothesis_result.model_dump(),
        state=planner.get_compressed_state(),
    )
    planner.update_phase_status("molecule_design", "completed")
    planner.update_phase_status("docking", "running")

    # ── 5. Docking Evaluator ──────────────────────────────
    from agents.docking_evaluator import DockingEvaluatorAgent
    docking_agent = DockingEvaluatorAgent(output_dir)
    docking_result = docking_agent.run(
        molecule_output=molecule_result.model_dump(),
        hypothesis_output=hypothesis_result.model_dump(),
        state=planner.get_compressed_state(),
    )
    planner.update_phase_status("docking", "completed")

    # ── 6. Synthesis Evaluator (optional) ─────────────────
    synthesis_result = None
    if config.features.ENABLE_CHEMICAL_SYNTHESIS:
        from agents.synthesis_evaluator import SynthesisEvaluatorAgent
        planner.update_phase_status("synthesis", "running")
        synthesis_agent = SynthesisEvaluatorAgent(output_dir)
        synthesis_result = synthesis_agent.run(
            molecule_output=molecule_result.model_dump(),
            state=planner.get_compressed_state(),
        )
        planner.update_phase_status("synthesis", "completed")
    else:
        planner.update_phase_status("synthesis", "skipped")

    # ── 7. Report Compiler ────────────────────────────────
    planner.update_phase_status("report", "running")
    from agents.report_compiler import ReportCompilerAgent
    compiler = ReportCompilerAgent(output_dir)
    execution_time = (time.time() - start_time) / 60.0

    report_result = compiler.run(
        hypothesis_output=hypothesis_result.model_dump(),
        molecule_output=molecule_result.model_dump(),
        docking_output=docking_result.model_dump(),
        synthesis_output=synthesis_result.model_dump() if synthesis_result else None,
        execution_time=execution_time,
        state=planner.get_compressed_state(),
    )
    planner.update_phase_status("report", "completed")

    # ── 8. Summary ────────────────────────────────────────
    total_time = (time.time() - start_time) / 60.0
    logger.info("=" * 60)
    logger.info("Pipeline complete in {:.1f} minutes", total_time)
    logger.info("Report saved to: {}", report_result.markdown_report_path)
    logger.info("Execution summary: {}", planner.get_execution_summary())
    logger.info("=" * 60)

    return report_result.model_dump()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    apply_cli_overrides(args)
    result = run_pipeline(target=args.target, output_dir=args.output)
    print(f"\n✅ Pipeline finished. Report: {result.get('markdown_report_path', 'N/A')}")


if __name__ == "__main__":
    main()