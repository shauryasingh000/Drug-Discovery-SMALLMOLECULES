# 🧬 Drug Discovery Pipeline

An end-to-end autonomous **Hypothesis-to-Report** drug discovery pipeline powered by Ollama LLMs, RDKit cheminformatics, and a multi-agent architecture with strict JSON output enforcement.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Setup](#setup)
- [Usage](#usage)
- [Pipeline Stages](#pipeline-stages)
- [JSON Output Examples](#json-output-examples)
- [Token Budget & Context Management](#token-budget--context-management)
- [Troubleshooting](#troubleshooting)
- [Project Structure](#project-structure)

---

## Overview

Given a **disease indication** or **biological target**, the pipeline:

1. **Mines** scientific literature and patents (semantic search + scraping)
2. **Selects** a druggable target and formulates a mechanistic hypothesis
3. **Generates** novel small-molecule drug candidates *in silico*
4. **Predicts** binding affinity via molecular docking
5. **Optionally** proposes a synthetic route (configurable flag)
6. **Compiles** a final project proposal in Markdown/PDF

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    MAIN ENTRY POINT                       │
│                      (main.py)                            │
├──────────┬──────────┬───────────┬──────────┬─────────────┤
│ PLANNER  │RETRIEVER │HYPOTHESIS │ MOLECULE │  DOCKING    │
│          │          │           │ DESIGNER │  EVALUATOR  │
├──────────┴──────────┴───────────┴──────────┴─────────────┤
│              SYNTHESIS (optional) → REPORT COMPILER       │
└──────────────────────────────────────────────────────────┘
         ▲           ▲            ▲
         │           │            │
    ┌────┴───┐  ┌────┴───┐  ┌────┴───┐
    │ Ollama │  │ Chroma │  │ RDKit  │
    │ Remote │  │  DB    │  │ Vina   │
    │/Local  │  │        │  │(opt)   │
    └────────┘  └────────┘  └────────┘
```

### Key Design Decisions

- **Strict JSON output:** Every agent validates its output against a Pydantic schema with automatic retry on failure
- **Remote-first Ollama:** Primary endpoint is remote (`http://remote-server:11434/v1`), with automatic failover to local
- **Context budget:** Maximum 8 000 tokens per LLM call (leaves 24 K for model reasoning on 32 K context models)
- **Optional modules:** Docking and synthesis can be toggled on/off via CLI flags or config

---

## Setup

### Ollama Configuration (Remote vs Local)

Edit `config.py` to control which Ollama instance is used:

```python
# config.py
class OllamaConfig:
    REMOTE_URL: str = "http://remote-server:11434/v1"
    LOCAL_URL: str = "http://localhost:11434/v1"
    HEALTH_CHECK_TIMEOUT: int = 5
    MAX_RETRIES: int = 3

class ModelConfig:
    EMBEDDING_MODEL: str = "nomic-embed-text"
    LLM_MODEL: str = "qwen2.5:32b"  # or "gemma2:27b"
```

**Pull required models on your Ollama server:**

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:32b    # or gemma2:27b
```

The client will:
1. Try the remote server first (timeout 5 s health check)
2. If remote fails, automatically fall back to local Ollama
3. If both fail, raise `RuntimeError`

### Environment Setup

```bash
# 1. Clone / navigate
cd drug_discovery_pipeline

# 2. Virtual environment (Python 3.10+)
python -m venv .venv && source .venv/bin/activate

# 3. Dependencies
pip install -r requirements.txt

# 4. RDKit (conda recommended)
conda install -c conda-forge rdkit
```

### Optional Tools

| Tool | Purpose | Installation |
|------|---------|-------------|
| AutoDock Vina | Real docking scores | `conda install -c conda-forge vina` |
| OpenBabel | Ligand PDB↔PDBQT | `conda install -c conda-forge openbabel` |

Without these, the pipeline **gracefully degrades** to mock scoring with a warning.

---

## Usage

```bash
# Basic run
python main.py --target "NSCLC"

# Enable synthesis route proposal
python main.py --target "EGFR" --synthesis

# Disable docking
python main.py --target "Alzheimer" --no-docking

# Disable patent search
python main.py --target "KRAS" --no-patents

# Override LLM model
python main.py --target "BRCA1" --model "gemma2:27b"

# Custom output directory
python main.py --target "PD-1" --output "my_outputs"
```

### Toggling Chemical Synthesis

Synthesis evaluation is **disabled by default**. Enable it in one of two ways:

1. **CLI flag:** `python main.py --target "EGFR" --synthesis`
2. **Config edit:** Set `ENABLE_CHEMICAL_SYNTHESIS = True` in `config.py`

When disabled, the synthesis agent returns:

```json
{
  "synthesis_routes": [],
  "synthesis_enabled": false,
  "message": "Chemical synthesis evaluation skipped per configuration"
}
```

---

## Pipeline Stages

### 1. Planner

Generates a structured execution plan with phase dependencies and time estimates. Respects feature flags (skips synthesis/docking when disabled). Logs every phase transition to `outputs/pipeline_log.jsonl`.

### 2. Retriever

- Searches **PubMed** (NCBI E-utilities) and **Semantic Scholar** for relevant papers
- Queries **PatentsView API** for patents (if `ENABLE_PATENT_SEARCH=True`)
- Looks up protein targets via **UniProt REST API**
- Embeds all abstracts into **ChromaDB** for semantic retrieval
- Extracts gene names from literature using curated target lists
- Ranks candidates by citation count, patent count, PDB availability, evidence length

### 3. Hypothesis

- Selects the top-ranked target
- Fetches binding-site residue info from PDB
- Formulates a mechanistic hypothesis via LLM
- Provides a confidence score (0.0–1.0) based on evidence strength
- Lists alternative targets

### 4. Molecule Designer

- Generates 20 molecules via RDKit scaffold decoration
- Computes QED, SA score, Lipinski violations, LogP, MW
- Filters by configurable criteria
- Ranks by composite score and returns top 5

### 5. Docking Evaluator

- Converts ligands to PDBQT format
- Runs AutoDock Vina in parallel (4 workers) with timeout
- Falls back to mock scoring if Vina is unavailable
- Reports binding affinity, ligand efficiency, and key interactions

### 6. Synthesis Evaluator (Optional)

- Computes RDKit-based SA score
- Estimates step count and identifies starting materials
- Rates feasibility as high/medium/low

### 7. Report Compiler

- Assembles all outputs into a formatted Markdown report
- Includes executive summary, target selection, molecule tables, docking results
- Saves to `outputs/reports/proposal_YYYYMMDD_HHMMSS.md`

---

## JSON Output Examples

### Planner

```json
{
  "task_id": "550e8400-e29b-41d4-a716-446655440000",
  "disease_or_target": "NSCLC",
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
```

### Retriever

```json
{
  "target_candidates": [
    {
      "gene_name": "EGFR",
      "uniprot_id": "P00533",
      "pdb_ids": ["1M17", "2ITY"],
      "evidence_summary": "Overexpressed in NSCLC with well-characterised ATP binding site",
      "literature_citations": ["PMID:12345", "PMID:67890"],
      "patent_count": 234
    }
  ],
  "total_papers_reviewed": 150,
  "total_patents_reviewed": 45,
  "retrieval_timestamp": "2025-01-15T10:30:00Z"
}
```

### Hypothesis

```json
{
  "selected_target": {
    "gene_name": "EGFR",
    "uniprot_id": "P00533",
    "pdb_id": "1M17",
    "binding_site_residues": ["L718", "V726", "A743", "M793"]
  },
  "hypothesis": {
    "mechanism": "ATP-competitive inhibition of the tyrosine kinase domain prevents autophosphorylation and downstream MAPK/PI3K signalling",
    "rationale": "Based on evidence from 15 clinical studies and 3 marketed TKIs",
    "confidence_score": 0.87
  },
  "alternative_targets": []
}
```

### Molecule Designer

```json
{
  "generated_molecules": [
    {
      "smiles": "CCN(CC)CCNC(=O)c1ccc2ncnc(Nc3ccc(F)c(Cl)c3)c2c1",
      "molecular_weight": 445.9,
      "logP": 4.2,
      "qed_score": 0.72,
      "sa_score": 2.8,
      "lipinski_violations": 0,
      "generation_method": "scaffold_decoration"
    }
  ],
  "shortlisted_count": 5,
  "filtering_criteria": {
    "max_molecular_weight": 500.0,
    "max_logP": 5.0,
    "min_qed": 0.3,
    "max_lipinski_violations": 2,
    "max_sa_score": 6.0
  }
}
```

### Docking Evaluator

```json
{
  "docking_results": [
    {
      "smiles": "CCN(CC)CCNC(=O)c1ccc2ncnc(Nc3ccc(F)c(Cl)c3)c2c1",
      "binding_affinity_kcal_mol": -8.4,
      "ligand_efficiency": 0.35,
      "pose_file": "outputs/poses/ligand_CCNCC.pdbqt",
      "key_interactions": ["H-bond with Met793", "Pi-stacking with Phe723"]
    }
  ],
  "receptor_pdb": "1M17",
  "docking_software": "AutoDock Vina 1.2.3"
}
```

### Report Compiler

```json
{
  "report_metadata": {
    "generated_at": "2025-01-15T12:45:00Z",
    "pipeline_version": "1.0.0",
    "total_execution_time_minutes": 42
  },
  "executive_summary": "Drug discovery proposal targeting EGFR...",
  "sections": {
    "target_selection": {...},
    "molecule_design": {...},
    "docking_analysis": {...},
    "synthesis_plan": null
  },
  "markdown_report_path": "outputs/reports/proposal_20250115_124500.md",
  "pdf_report_path": null
}
```

---

## Token Budget & Context Management

### Per-Call Budget: 8 000 tokens

Every LLM call is capped at 8 K tokens to preserve 24 K tokens for model reasoning (on 32 K context models like `qwen2.5:32b`).

### Strategies

| Strategy | Description |
|----------|-------------|
| **Automatic chunking** | Long documents split into ≤8 K token chunks |
| **Sliding window** | Overlapping chunks (15 % overlap) preserve cross-boundary context |
| **Summarisation** | Literature batches compressed to key findings only |
| **State compression** | Only essential fields passed between agents |
| **Priority truncation** | Least-critical fields dropped first when over budget |

### Token Counting

Uses `tiktoken` with `cl100k_base` encoding:

```python
from utils.context_manager import count_tokens
tokens = count_tokens("Your long literature review text here...")
```

---

## Troubleshooting

### JSON Parsing Errors

**Symptom:** `ValueError: Failed to produce valid JSON after 3 attempts`

**Causes & Solutions:**

1. **Model adds markdown fences** (```json … ```) → Automatically stripped by `JSONValidator.clean_response()`
2. **Escaped quotes in long text fields** → `JSON_ENFORCEMENT_SUFFIX` is appended to all prompts
3. **Non-ASCII characters** → Handled by `ensure_ascii=False` in json.dumps
4. **Wrong model** → Use `qwen2.5:32b` or `gemma2:27b`; smaller models may struggle with strict JSON

**Retry logic:** On validation failure, the agent re-sends the prompt with the specific error included as a hint, up to 3 times.

### Ollama Connection Issues

**Symptom:** `RuntimeError: All Ollama endpoints are unreachable`

1. Check remote server: `curl http://remote-server:11434/api/tags`
2. Check local Ollama: `curl http://localhost:11434/api/tags`
3. Verify model is pulled: `ollama list | grep qwen2.5`
4. Check firewall rules for port 11434

### RDKit Import Errors

```bash
# Conda (recommended)
conda install -c conda-forge rdkit

# Pip fallback
pip install rdkit
```

### Mock Docking Scores

**Symptom:** `AutoDock Vina not available — using mock scoring`

This is **expected behaviour** when Vina is not installed. The pipeline continues with heuristic affinity estimates. To enable real docking:

```bash
conda install -c conda-forge vina openbabel
```

### ChromaDB Reset

Vector embeddings are stored in `data/vectorstore/`. To clear and re-index:

```bash
rm -rf data/vectorstore/
python main.py --target "your_target"
```

### Logs

- **Structured pipeline log:** `outputs/pipeline_log.jsonl`
- **Error log:** `outputs/error_log.jsonl`

Both are JSONL files (one JSON object per line) that can be replayed or analysed with standard tools.

---

## Project Structure

```
drug_discovery_pipeline/
├── main.py                     # CLI entry point
├── config.py                   # Configuration dataclasses
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── agents/
│   ├── __init__.py
│   ├── planner.py              # Pipeline orchestrator
│   ├── retriever.py            # Literature & patent mining
│   ├── hypothesis.py           # Target selection & hypothesis
│   ├── molecule_designer.py    # De novo molecule generation
│   ├── docking_evaluator.py    # Binding affinity prediction
│   ├── synthesis_evaluator.py  # Synthetic route proposal (optional)
│   └── report_compiler.py      # Final Markdown report
├── tools/
│   ├── __init__.py
│   ├── literature_search.py    # PubMed / Semantic Scholar APIs
│   ├── patent_search.py        # PatentsView API
│   ├── target_lookup.py        # UniProt / PDB REST APIs
│   ├── docking.py              # AutoDock Vina wrapper
│   ├── molecule_generator.py   # RDKit scaffold enumeration
│   └── synthesis_checker.py    # SA score & route estimation
├── utils/
│   ├── __init__.py
│   ├── prompts.py              # JSON-enforced prompt templates
│   ├── helpers.py              # Logging, directory management
│   ├── ollama_client.py        # Smart remote/local failover
│   ├── json_validator.py       # Schema validation & retry
│   └── context_manager.py      # Token counting & chunking
├── schemas/
│   ├── __init__.py             # All Pydantic models (re-exported)
│   ├── molecule.py             # Molecule-specific schemas
│   └── docking.py              # Docking & synthesis schemas
├── outputs/
│   ├── pipeline_log.jsonl      # Structured execution log
│   ├── error_log.jsonl         # Error log
│   ├── reports/                # Generated Markdown reports
│   └── poses/                  # Docking pose files
└── data/
    └── vectorstore/            # ChromaDB persistence
```

---

## License

This project is provided as-is for research and educational purposes.
