"""
Skill Registry and Base Skill class for DeerFlow Communication Skills.
"""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
from typing import Any, Optional, Type

from .schemas import SkillConfig, SkillResult

logger = logging.getLogger(__name__)


class SkillBase:
    """Base class for all DeerFlow communication skills.

    Each skill must implement the `execute` method, which receives
    a SkillConfig and returns a SkillResult.
    """

    name: str = "base"
    description: str = "Base skill"
    version: str = "0.1.0"
    supported_formats: list[str] = []
    requires_llm: bool = True

    def execute(self, config: SkillConfig) -> SkillResult:
        raise NotImplementedError(f"Skill '{self.name}' must implement execute()")

    def validate_input(self, config: SkillConfig) -> bool:
        if not config.input_path or not config.input_path.strip():
            return True  # empty path - caller should check
        input_path = Path(config.input_path)
        if not input_path.exists():
            logger.error(f"Input path does not exist: {config.input_path}")
            return False
        if self.supported_formats:
            suffix = input_path.suffix.lower()
            if suffix not in self.supported_formats:
                logger.warning(
                    f"Unexpected format '{suffix}' for skill '{self.name}'. "
                    f"Supported: {self.supported_formats}"
                )
        return True

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}(name='{self.name}', v{self.version})>"


class SkillRegistry:
    """Registry for managing and loading DeerFlow communication skills."""

    def __init__(self):
        self._skills: dict[str, SkillBase] = {}
        self._register_builtin_skills()

    def _register_builtin_skills(self):
        """Auto-register built-in skills from the package."""
        builtin = {
            "academic_paper_review": (
                "deerflow_skills.academic_paper_review.skill",
                "AcademicPaperReviewSkill",
            ),
            "chart_visualization": (
                "deerflow_skills.chart_visualization.skill",
                "ChartVisualizationSkill",
            ),
            "data_analysis": (
                "deerflow_skills.data_analysis.skill",
                "DataAnalysisSkill",
            ),
            "code_documentation": (
                "deerflow_skills.code_documentation.skill",
                "CodeDocumentationSkill",
            ),
            "deep_research": (
                "deerflow_skills.deep_research.skill",
                "DeepResearchSkill",
            ),
            "algorithm_extraction": (
                "deerflow_skills.algorithm_extraction.skill",
                "AlgorithmExtractionSkill",
            ),
            "matlab_runner": (
                "deerflow_skills.matlab_runner.skill",
                "MatlabRunnerSkill",
            ),
            "simulation_analysis": (
                "deerflow_skills.simulation_analysis.skill",
                "SimulationAnalysisSkill",
            ),
            "word_report": (
                "deerflow_skills.word_report.skill",
                "WordReportSkill",
            ),
            "algorithm_verification": (
                "deerflow_skills.algorithm_verification.skill",
                "AlgorithmVerificationSkill",
            ),
        }

        for name, (module_path, class_name) in builtin.items():
            try:
                module = importlib.import_module(module_path)
                skill_class: Type[SkillBase] = getattr(module, class_name)
                self.register(name, skill_class())
            except (ImportError, AttributeError) as e:
                logger.debug(f"Skill '{name}' not available: {e}")

    def register(self, name: str, skill: SkillBase) -> None:
        self._skills[name] = skill
        logger.info(f"Registered skill: {name} (v{skill.version})")

    def load(self, name: str) -> SkillBase:
        if name not in self._skills:
            available = ", ".join(self._skills.keys())
            raise KeyError(f"Skill '{name}' not found. Available skills: {available}")
        return self._skills[name]

    def list_skills(self) -> list[dict[str, str]]:
        return [
            {"name": s.name, "description": s.description, "version": s.version}
            for s in self._skills.values()
        ]

    def run(
        self,
        skill_name: str,
        input_path: str,
        output_path: Optional[str] = None,
        **params: Any,
    ) -> SkillResult:
        skill = self.load(skill_name)
        config = SkillConfig(
            skill_name=skill_name,
            input_path=input_path,
            output_path=output_path,
            params=params,
        )
        return skill.execute(config)
