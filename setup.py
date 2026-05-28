"""
DeerFlow Communication Skills Toolchain
面向无线通信研究的 AI Agent 驱动工具链
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="deerflow-comm-skills",
    version="0.1.0",
    author="LI RUI AN",
    author_email="liruian@example.com",
    description="AI Agent-driven skill toolchain for wireless communication research",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/YOUR_USERNAME/xiaomi-mimo-agent-toolchain",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "matplotlib>=3.7.0",
        "pandas>=2.0.0",
        "pydantic>=2.0.0",
        "rich>=13.0.0",
        "click>=8.0.0",
        "jinja2>=3.1.0",
        "PyYAML>=6.0",
        "flask>=3.0.0",
        "PyPDF2>=3.0.0",
    ],
    extras_require={
        "deerflow": [
            "langgraph>=0.2.0",
            "langchain>=0.3.0",
        ],
        "viz": [
            "plotly>=5.14.0",
            "seaborn>=0.12.0",
        ],
        "qt": [
            "PySide6>=6.6.0",
        ],
        "all": [
            "langgraph>=0.2.0",
            "langchain>=0.3.0",
            "plotly>=5.14.0",
            "seaborn>=0.12.0",
            "PySide6>=6.6.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "deerflow-review=deerflow_skills.cli:review",
            "deerflow-viz=deerflow_skills.cli:viz",
            "deerflow-docs=deerflow_skills.cli:docs",
            "deerflow-research=deerflow_skills.cli:research",
            "deerflow-agent=deerflow_skills.cli:agent",
            "deerflow-web=deerflow_skills.web.app:main",
            "deerflow-qt=deerflow_skills.qt_app:main",
        ],
        "deerflow_skills": [
            "academic_paper_review=deerflow_skills.academic_paper_review:AcademicPaperReviewSkill",
            "chart_visualization=deerflow_skills.chart_visualization:ChartVisualizationSkill",
            "data_analysis=deerflow_skills.data_analysis:DataAnalysisSkill",
            "code_documentation=deerflow_skills.code_documentation:CodeDocumentationSkill",
            "deep_research=deerflow_skills.deep_research:DeepResearchSkill",
        ],
    },
)
