"""
Command-line interface for DeerFlow Communication Skills.
Provides standalone CLI tools for each skill.
"""

import click
import json
from pathlib import Path

from .registry import SkillRegistry
from .schemas import SkillConfig


@click.group()
@click.version_option(version="0.1.0", prog_name="deerflow-comm-skills")
def main():
    """DeerFlow Communication Skills Toolchain CLI.

    AI Agent-driven tools for wireless communication research.
    """
    pass


@main.command()
@click.argument("paper_path", type=click.Path(exists=True))
@click.option(
    "--format", "-f",
    type=click.Choice(["ieee", "acm", "springer", "general"]),
    default="ieee",
    help="Review standard to apply.",
)
@click.option(
    "--output", "-o",
    type=click.Path(),
    default=None,
    help="Path to save review report.",
)
@click.option("--json-output", is_flag=True, help="Output as JSON.")
def review(paper_path, format, output, json_output):
    """Review an academic paper.

    PAPER_PATH: Path to the paper (PDF, LaTeX, or Markdown).
    """
    registry = SkillRegistry()
    skill = registry.load("academic_paper_review")

    config = SkillConfig(
        skill_name="academic_paper_review",
        input_path=paper_path,
        output_path=output,
        params={"review_standard": format},
    )
    result = skill.execute(config)

    if json_output:
        click.echo(json.dumps({
            "success": result.success,
            "summary": result.summary,
            "metrics": result.metrics,
            "errors": result.errors,
        }, indent=2, ensure_ascii=False))
    else:
        click.echo(f"Success: {result.success}")
        click.echo(f"\n{result.summary}")
        if result.errors:
            click.echo(f"\nErrors: {result.errors}")


@main.command()
@click.argument("data_path", type=click.Path(exists=True))
@click.option(
    "--type", "-t", "chart_type",
    type=click.Choice(["cdf", "rmse_vs_snr", "heatmap", "boxplot", "bar", "line"]),
    default="cdf",
    help="Chart type to generate.",
)
@click.option(
    "--output", "-o",
    type=click.Path(),
    default=None,
    help="Path to save the chart.",
)
def viz(data_path, chart_type, output):
    """Generate publication-quality charts from simulation data.

    DATA_PATH: Path to data file (.mat, .npy, .csv, .json).
    """
    registry = SkillRegistry()
    skill = registry.load("chart_visualization")

    config = SkillConfig(
        skill_name="chart_visualization",
        input_path=data_path,
        output_path=output,
        params={"chart_type": chart_type},
    )
    result = skill.execute(config)

    click.echo(f"Success: {result.success}")
    click.echo(f"\n{result.summary}")
    if result.output_path:
        click.echo(f"Output saved to: {result.output_path}")


@main.command()
@click.argument("source_dir", type=click.Path(exists=True))
@click.option(
    "--format", "-f",
    type=click.Choice(["markdown", "latex", "html"]),
    default="markdown",
    help="Output documentation format.",
)
@click.option(
    "--output", "-o",
    type=click.Path(),
    default=None,
    help="Path to save documentation.",
)
def docs(source_dir, format, output):
    """Generate documentation from source code.

    SOURCE_DIR: Path to source code directory.
    """
    registry = SkillRegistry()
    skill = registry.load("code_documentation")

    config = SkillConfig(
        skill_name="code_documentation",
        input_path=source_dir,
        output_path=output,
        params={"output_format": format},
    )
    result = skill.execute(config)

    click.echo(f"Success: {result.success}")
    click.echo(f"\n{result.summary}")


@main.command()
@click.argument("query")
@click.option(
    "--output", "-o",
    type=click.Path(),
    default=None,
    help="Path to save research report.",
)
def research(query, output):
    """Conduct deep research on a topic.

    QUERY: Research question or topic.
    """
    registry = SkillRegistry()
    skill = registry.load("deep_research")

    config = SkillConfig(
        skill_name="deep_research",
        input_path="",  # Query-based, no file input required
        output_path=output,
        params={"query": query},
    )
    result = skill.execute(config)

    click.echo(f"Success: {result.success}")
    click.echo(f"\n{result.summary}")


@main.command()
def list_skills():
    """List all available skills."""
    registry = SkillRegistry()
    skills = registry.list_skills()

    click.echo(f"\n{'='*60}")
    click.echo("  DeerFlow Communication Skills - Available Skills")
    click.echo(f"{'='*60}\n")

    for skill in skills:
        click.echo(f"  📦 {skill['name']} (v{skill['version']})")
        click.echo(f"     {skill['description']}\n")


if __name__ == "__main__":
    main()
