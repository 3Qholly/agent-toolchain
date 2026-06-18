"""
Skill schemas and data models for DeerFlow Communication Skills.
"""

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional, Literal
from enum import Enum
from pathlib import Path


def safe_filename(name: str, max_len: int = 30) -> str:
    """Convert a name to a safe, short filename stem.

    Rules:
    - Keep only alphanumeric, underscore, hyphen
    - Collapse consecutive underscores
    - Strip leading/trailing underscores
    - Truncate to max_len characters
    """
    safe = re.sub(r"[^a-zA-Z0-9_\-]", "_", name)
    safe = re.sub(r"_+", "_", safe).strip("_")
    # If too long, take first 3 meaningful words then truncate
    if len(safe) > max_len:
        words = [w for w in safe.split("_") if w]
        if len(words) > 3:
            safe = "_".join(words[:3])
        safe = safe[:max_len].rstrip("_")
    return safe or "algo"


def get_session_output_dir(task_name: str = "task", session_id: Optional[str] = None) -> Path:
    """Create (if needed) and return a per-session output directory under outputs/.

    Structure:
        <project_root>/outputs/<YYYYMMDD_HHMMSS>_<task_name>/

    Args:
        task_name: Short label for the session (e.g. "verify", "extract", "agent").
        session_id: Optional explicit session identifier. If None, a timestamp is used.

    Returns:
        Path to the session directory (guaranteed to exist).
    """
    root = Path(__file__).resolve().parent.parent.parent  # project root
    outputs_root = root / "outputs"
    safe_task = safe_filename(task_name, max_len=20)
    if session_id:
        folder = f"{session_id}_{safe_task}"
    else:
        folder = f"{datetime.now():%Y%m%d_%H%M%S}_{safe_task}"
    session_dir = outputs_root / folder
    session_dir.mkdir(parents=True, exist_ok=True)
    return session_dir


def extract_json(text: str, expect: str = "object") -> Any:
    """Robustly extract JSON from LLM response text.

    Tries in order:
    1. Direct json.loads on the full text
    2. Extract content from ```json ... ``` code blocks
    3. Balanced-brace/bracket extraction with depth tracking

    Args:
        text: Raw LLM response text
        expect: "object" to look for {...}, "array" to look for [...]
    """
    # 1. Direct parse
    text = text.strip()
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        pass

    # 2. Code block extraction
    code_block = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if code_block:
        try:
            return json.loads(code_block.group(1).strip())
        except (json.JSONDecodeError, ValueError):
            pass

    # 3. Balanced delimiter extraction
    open_ch, close_ch = ("{", "}") if expect == "object" else ("[", "]")
    first_open = text.find(open_ch)
    if first_open == -1:
        raise ValueError(f"No {open_ch} found in LLM response")

    depth = 0
    in_string = False
    escape_next = False
    for i in range(first_open, len(text)):
        ch = text[i]
        if escape_next:
            escape_next = False
            continue
        if ch == "\\":
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[first_open:i + 1])
                except (json.JSONDecodeError, ValueError) as e:
                    raise ValueError(f"Extracted JSON is invalid: {e}")

    raise ValueError(f"Unbalanced {open_ch}/{close_ch} in LLM response")


class SkillStatus(str, Enum):
    """Execution status of a skill."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class ReviewStandard(str, Enum):
    """Academic review standards."""
    IEEE = "ieee"
    ACM = "acm"
    SPRINGER = "springer"
    GENERAL = "general"


class ChartType(str, Enum):
    """Supported chart types for visualization."""
    CDF = "cdf"
    RMSE_SNR = "rmse_vs_snr"
    HEATMAP = "heatmap"
    BOXPLOT = "boxplot"
    BAR = "bar"
    LINE = "line"
    SCATTER = "scatter"


class OutputFormat(str, Enum):
    """Supported documentation output formats."""
    MARKDOWN = "markdown"
    LATEX = "latex"
    HTML = "html"
    RST = "rst"


class DataFormat(str, Enum):
    """Supported input data formats."""
    MAT = ".mat"
    NPY = ".npy"
    CSV = ".csv"
    JSON = ".json"
    NPZ = ".npz"


@dataclass
class SkillConfig:
    """Configuration for a skill execution.

    Attributes:
        skill_name: Name of the skill to execute.
        input_path: Path to input file or directory.
        output_path: Path to save output.
        params: Additional keyword parameters for the skill.
        model: Preferred LLM model (default: auto-select).
        timeout: Maximum execution time in seconds.
    """
    skill_name: str
    input_path: str
    output_path: Optional[str] = None
    params: dict[str, Any] = field(default_factory=dict)
    model: str = "auto"
    timeout: int = 300
    matlab_path: Optional[str] = None


@dataclass
class SkillResult:
    """Result from a skill execution.

    Attributes:
        success: Whether the execution succeeded.
        output_path: Path to generated output file(s).
        summary: Human-readable summary of results.
        metrics: Quantitative metrics from the execution.
        errors: Error messages if execution failed.
        artifacts: List of generated artifact file paths.
    """
    success: bool
    output_path: Optional[str] = None
    summary: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)


@dataclass
class PaperReviewResult:
    """Structured academic paper review result.

    Attributes:
        overall_score: Overall paper score (0-100).
        technical_depth: Technical innovation and rigor score.
        experimental_quality: Experiment design and validation score.
        clarity: Writing clarity and organization score.
        novelty: Originality and contribution score.
        strengths: Key strengths identified.
        weaknesses: Key weaknesses and improvement suggestions.
        recommendation: Accept / Minor Revision / Major Revision / Reject.
    """
    overall_score: float
    technical_depth: float
    experimental_quality: float
    clarity: float
    novelty: float
    strengths: list[str] = field(default_factory=list)
    weaknesses: list[str] = field(default_factory=list)
    recommendation: str = "Minor Revision"
    detailed_comments: str = ""

    # ==== 深度阅读字段 ====
    title: str = ""
    authors: str = ""
    research_problem: str = ""
    research_motivation: str = ""
    methodology_breakdown: str = ""
    mathematical_core: str = ""
    experiment_setup: str = ""
    key_results: str = ""
    contributions: list[str] = field(default_factory=list)
    limitations_paper: list[str] = field(default_factory=list)
    limitations_observed: list[str] = field(default_factory=list)
    key_references: list[str] = field(default_factory=list)
    reproducibility_assessment: str = ""
    practical_value: str = ""
    future_directions: list[str] = field(default_factory=list)
    critical_questions: list[str] = field(default_factory=list)
    reading_guide: str = ""

@dataclass
class DataAnalysisReport:
    """Structured data analysis report.

    Attributes:
        num_samples: Number of data samples analyzed.
        num_features: Number of features/dimensions.
        missing_rate: Percentage of missing values.
        outliers_detected: Number of outliers found.
        correlation_matrix: Feature correlation matrix (if computed).
        summary_stats: Descriptive statistics dictionary.
    """
    num_samples: int = 0
    num_features: int = 0
    missing_rate: float = 0.0
    outliers_detected: int = 0
    correlation_matrix: Optional[Any] = None
    summary_stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class ResearchReport:
    """Structured deep research report.

    Attributes:
        query: Original research query.
        papers_found: Number of relevant papers found.
        key_findings: Summary of key findings.
        trend_analysis: Technology trend analysis.
        comparison_table: Multi-method comparison table (markdown).
        research_gaps: Identified research gaps.
        recommended_directions: Recommended future directions.
    """
    query: str = ""
    papers_found: int = 0
    key_findings: str = ""
    trend_analysis: str = ""
    comparison_table: str = ""
    research_gaps: list[str] = field(default_factory=list)
    recommended_directions: list[str] = field(default_factory=list)


@dataclass
class AlgorithmExtraction:
    algorithm_name: str = ""
    pseudocode: str = ""
    matlab_code: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    consistency_score: float = 0.0
    issues: list[str] = field(default_factory=list)

    # ==== 深度算法分析字段 ====
    algorithm_family: str = ""
    input_output_spec: str = ""
    convergence_analysis: str = ""
    complexity_analysis: str = ""
    assumptions: list[str] = field(default_factory=list)
    applicable_scenarios: list[str] = field(default_factory=list)
    comparison_with_alternatives: str = ""
    implementation_pitfalls: list[str] = field(default_factory=list)
    extension_ideas: list[str] = field(default_factory=list)

    # ==== 一致性检查字段 ====
    step_consistency: dict[str, Any] = field(default_factory=dict)
    param_consistency: dict[str, Any] = field(default_factory=dict)
    formula_issues: list[str] = field(default_factory=list)

    # ==== Wireless localization algorithm design audit ====
    localization_problem: str = ""
    measurement_model: str = ""
    algorithm_creation_logic: str = ""
    creation_logic_issues: list[str] = field(default_factory=list)
    matlab_applicability: str = ""

@dataclass
class SimulationMetrics:
    rmse: float = 0.0
    accuracy: float = 0.0
    recall: float = 0.0
    precision: float = 0.0
    f1_score: float = 0.0
    crlb: Optional[float] = None
    execution_time: float = 0.0
    convergence_rate: float = 0.0


@dataclass
class ComparisonResult:
    own_algorithm: str = ""
    comparison_algorithms: list[dict[str, Any]] = field(default_factory=list)
    superiority_analysis: str = ""
    weakness_analysis: str = ""
    future_directions: list[str] = field(default_factory=list)
