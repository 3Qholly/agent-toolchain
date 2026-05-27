# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

DeerFlow Communication Skills Toolchain — an AI Agent-driven toolkit for wireless communication researchers, built on the [DeerFlow](https://github.com/bytedance/deer-flow) framework. It provides skills for academic paper review, chart visualization, data analysis, code documentation, deep research, algorithm extraction, MATLAB simulation, and simulation analysis. Package name: `deerflow-comm-skills`, source lives in `src/deerflow_skills/`.

## Commands

### Install
```bash
pip install -e .                # core install
pip install -e ".[dev,test]"    # dev + test extras
```

### Run tests
```bash
pytest tests/ --cov=deerflow_skills --cov-report=term-missing -v
```

### Lint & format
```bash
ruff check src/ examples/
ruff format --check src/ examples/
```

### Type check
```bash
mypy src/deerflow_skills/ --ignore-missing-imports
```

### CLI commands (after install)
```bash
python -m deerflow_skills.cli review paper.pdf --format ieee
python -m deerflow_skills.cli extract-algorithm paper.pdf
python -m deerflow_skills.cli run-matlab simulation.m --timeout 300
python -m deerflow_skills.cli verify paper.pdf --project-dir output/
python -m deerflow_skills.cli analyze-simulation data.csv --threshold 3.0
python -m deerflow_skills.cli research --query "WSN localization"
python -m deerflow_skills.cli generate-report --title "WSN"
python -m deerflow_skills.cli chart --chart-type cdf --input data.csv
python -m deerflow_skills.cli docs src/ --format markdown
python -m deerflow_skills.cli interactive
```

### Smoke test
```bash
python examples/wsn_localization_demo.py --n_anchors 6 --n_monte_carlo 20 --malicious_ratio 0.2 --skip_skills
```

## Architecture

### Skill system
Every skill inherits from `SkillBase` (in `registry.py`) and implements `execute(config: SkillConfig) -> SkillResult`. Skills are auto-registered in `SkillRegistry.__init__` via a hardcoded dict mapping name → (module_path, class_name). The registry is the single entry point for loading and running skills.

### Key modules
- `registry.py` — `SkillBase` (abstract base) + `SkillRegistry` (auto-registers all 10 built-in skills)
- `schemas.py` — All dataclasses: `SkillConfig`, `SkillResult`, `PaperReviewResult`, `AlgorithmExtraction`, `SimulationMetrics`, `ComparisonResult`, plus enums (`SkillStatus`, `ReviewStandard`, `ChartType`, `OutputFormat`, `DataFormat`)
- `llm_interface.py` — `LLMInterface` singleton with multi-provider support (OpenAI, DeepSeek, Qwen, Zhipu, Kimi). Falls back to rule-based analysis when no API key is set. Env vars: `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, `DASHSCOPE_API_KEY`, `ZHIPU_API_KEY`, `MOONSHOT_API_KEY`
- `_load_env.py` — Loads `.env` from project root (two levels up from the file) without overriding existing env vars
- `cli.py` — Click-based CLI entry point, all commands go through `SkillRegistry`
- `pdf_utils.py` — PDF text extraction using vendored PyPDF2 (`_vendor/PyPDF2/`)

### Skills (each in its own subdirectory under `src/deerflow_skills/`)
| Skill | Directory | Purpose |
|-------|-----------|---------|
| `academic_paper_review` | `academic_paper_review/` | PDF paper review with LLM + rule-based fallback |
| `algorithm_extraction` | `algorithm_extraction/` | Extract algorithms from papers, generate MATLAB code |
| `algorithm_verification` | `algorithm_verification/` | Full pipeline: paper → algorithm → MATLAB → simulation → report |
| `chart_visualization` | `chart_visualization/` | IEEE-style plots (CDF, RMSE vs SNR, heatmap, boxplot, etc.) |
| `code_documentation` | `code_documentation/` | Auto-generate docs from Python/MATLAB code |
| `data_analysis` | `data_analysis/` | Sensor data analysis (outlier detection, missing values, stats) |
| `deep_research` | `deep_research/` | Literature survey and trend analysis |
| `matlab_runner` | `matlab_runner/` | Execute MATLAB .m files |
| `simulation_analysis` | `simulation_analysis/` | Analyze simulation results (RMSE, accuracy, recall) |
| `word_report` | `word_report/` | Generate Word reports from skill outputs |

### LLM integration pattern
Skills attempt LLM-powered analysis first (via `llm_interface.get_llm()`), then fall back to rule-based heuristics if no API key is configured. The LLM calls use raw `urllib.request` (no SDK dependency) against OpenAI-compatible APIs.

### Web interface
`src/deerflow_skills/web/app.py` provides a Flask-based web UI. Upload files go to `src/deerflow_skills/web/uploads/`.

## Python version
CI tests on 3.10, 3.11, 3.12. Minimum supported: 3.9 (per setup.py).
