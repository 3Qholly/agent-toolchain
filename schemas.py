"""
Skill schemas and data models for DeerFlow Communication Skills.
"""

from dataclasses import dataclass, field
from typing import Any, Optional, Literal
from enum import Enum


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
