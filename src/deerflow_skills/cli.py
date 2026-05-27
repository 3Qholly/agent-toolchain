"""
Command-line interface for DeerFlow Communication Skills.
"""

import click
import json
from pathlib import Path

from .registry import SkillRegistry
from .schemas import SkillConfig


@click.group()
@click.version_option(version="1.1.0", prog_name="deerflow-comm-skills")
def main():
    """DeerFlow Communication Skills Toolchain CLI.

    AI Agent-driven tools for wireless communication research.
    """
    pass


@main.command()
@click.argument("paper_path", type=click.Path(exists=True))
@click.option("--format", "-f", type=click.Choice(["ieee", "acm", "springer", "general"]), default="ieee")
@click.option("--output", "-o", type=click.Path(), default=None)
@click.option("--json-output", is_flag=True)
def review(paper_path, format, output, json_output):
    """Review an academic paper."""
    registry = SkillRegistry()
    skill = registry.load("academic_paper_review")
    config = SkillConfig(skill_name="academic_paper_review", input_path=paper_path, output_path=output, params={"review_standard": format})
    result = skill.execute(config)
    if json_output:
        import json as _json
        print(_json.dumps({"success": result.success, "summary": result.summary, "metrics": result.metrics, "errors": result.errors}, indent=2, ensure_ascii=False))
    else:
        click.echo(f"\n  {'succeed' if result.success else 'fail'} {result.summary}")


@main.command()
@click.argument("paper_path", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), default=None)
@click.option("--json-output", is_flag=True)
def extract_algorithm(paper_path, output, json_output):
    """Extract algorithms from a paper and generate MATLAB code."""
    registry = SkillRegistry()
    skill = registry.load("algorithm_extraction")
    config = SkillConfig(skill_name="algorithm_extraction", input_path=paper_path, output_path=output)
    result = skill.execute(config)
    if json_output:
        import json as _json
        print(_json.dumps({"success": result.success, "summary": result.summary, "metrics": result.metrics, "artifacts": result.artifacts}, indent=2, ensure_ascii=False))
    else:
        click.echo(f"\n  {'succeed' if result.success else 'fail'} {result.summary}")


@main.command()
@click.argument("matlab_file", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), default=None)
@click.option("--timeout", "-t", type=int, default=300)
@click.option("--json-output", is_flag=True)
def run_matlab(matlab_file, output, timeout, json_output):
    """Run MATLAB simulation from .m file."""
    registry = SkillRegistry()
    skill = registry.load("matlab_runner")
    config = SkillConfig(skill_name="matlab_runner", input_path=matlab_file, output_path=output, timeout=timeout)
    result = skill.execute(config)
    if json_output:
        import json as _json
        print(_json.dumps({"success": result.success, "summary": result.summary, "metrics": result.metrics, "errors": result.errors}, indent=2, ensure_ascii=False))
    else:
        click.echo(f"\n  {'succeed' if result.success else 'fail'} {result.summary}")


@main.command()
@click.argument("paper_path", type=click.Path(exists=True))
@click.option("--project-dir", "-p", required=True, help="Project folder name for output")
@click.option("--timeout", "-t", type=int, default=600)
@click.option("--json-output", is_flag=True)
def verify(paper_path, project_dir, timeout, json_output):
    """Full algorithm verification pipeline.

    Upload paper -> understand algorithm -> generate MATLAB -> run simulation -> analyze -> report.
    All results saved in the specified project folder.
    """
    registry = SkillRegistry()
    skill = registry.load("algorithm_verification")
    config = SkillConfig(
        skill_name="algorithm_verification",
        input_path=paper_path,
        output_path=project_dir,
        timeout=timeout,
        params={"project_dir": project_dir},
    )
    result = skill.execute(config)
    if json_output:
        import json as _json
        print(_json.dumps({"success": result.success, "summary": result.summary, "metrics": result.metrics, "errors": result.errors}, indent=2, ensure_ascii=False))
    else:
        click.echo(f"\n  {'OK' if result.success else 'FAIL'} {result.summary}")


@main.command()
@click.argument("data_file", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), default=None)
@click.option("--threshold", type=float, default=3.0, help="Accuracy threshold in meters")
@click.option("--json-output", is_flag=True)
def analyze_simulation(data_file, output, threshold, json_output):
    """Analyze simulation results and compute RMSE, accuracy, recall."""
    registry = SkillRegistry()
    skill = registry.load("simulation_analysis")
    config = SkillConfig(skill_name="simulation_analysis", input_path=data_file, output_path=output, params={"threshold": threshold})
    result = skill.execute(config)
    if json_output:
        import json as _json
        print(_json.dumps({"success": result.success, "summary": result.summary, "metrics": result.metrics}, indent=2, ensure_ascii=False))
    else:
        click.echo(f"\n  {'succeed' if result.success else 'fail'} {result.summary}")


@main.command()
@click.option("--query", "-q", required=True, help="Research topic or keywords")
@click.option("--algorithm", "-a", default=None, help="Your algorithm name for comparison analysis")
@click.option("--output", "-o", type=click.Path(), default=None)
@click.option("--json-output", is_flag=True)
def research(query, algorithm, output, json_output):
    """Deep research with literature survey and comparison algorithm analysis."""
    registry = SkillRegistry()
    skill = registry.load("deep_research")
    params = {"query": query, "include_comparison": bool(algorithm)}
    if algorithm:
        params["own_algorithm"] = algorithm
    config = SkillConfig(skill_name="deep_research", input_path="", output_path=output, params=params)
    result = skill.execute(config)
    if json_output:
        import json as _json
        print(_json.dumps({"success": result.success, "summary": result.summary, "metrics": result.metrics}, indent=2, ensure_ascii=False))
    else:
        click.echo(f"\n  {'succeed' if result.success else 'fail'} {result.summary}")


@main.command()
@click.option("--input", "-i", type=click.Path(), default=None, help="Input JSON with report sections")
@click.option("--title", default="WSN", help="Report title")
@click.option("--output", "-o", type=click.Path(), default=None)
@click.option("--aggregate/--no-aggregate", default=True, help="Auto-discover results from other skills")
@click.option("--json-output", is_flag=True)
def generate_report(input, title, output, aggregate, json_output):
    """Generate Word report from analysis results."""
    registry = SkillRegistry()
    skill = registry.load("word_report")
    params = {"title": title, "aggregate": aggregate}
    config = SkillConfig(skill_name="word_report", input_path=input or "", output_path=output, params=params)
    result = skill.execute(config)
    if json_output:
        import json as _json
        print(_json.dumps({"success": result.success, "summary": result.summary, "artifacts": result.artifacts}, indent=2, ensure_ascii=False))
    else:
        click.echo(f"\n  {'succeed' if result.success else 'fail'} {result.summary}")


@main.command()
@click.option("--chart-type", "-c", default="cdf", type=click.Choice(["cdf", "rmse_vs_snr", "heatmap", "boxplot", "bar", "line", "scatter"]))
@click.option("--input", "-i", type=click.Path(), default=None)
@click.option("--output", "-o", type=click.Path(), default=None)
def chart(chart_type, input, output):
    """Generate charts from simulation data."""
    registry = SkillRegistry()
    skill = registry.load("chart_visualization")
    config = SkillConfig(skill_name="chart_visualization", input_path=input or "", output_path=output, params={"chart_type": chart_type})
    result = skill.execute(config)
    click.echo(f"\n  {'succeed' if result.success else 'fail'} {result.summary}")


@main.command()
@click.argument("data_file", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), default=None)
def analyze(data_file, output):
    """Analyze sensor data."""
    registry = SkillRegistry()
    skill = registry.load("data_analysis")
    config = SkillConfig(skill_name="data_analysis", input_path=data_file, output_path=output)
    result = skill.execute(config)
    click.echo(f"\n  {'succeed' if result.success else 'fail'} {result.summary}")


@main.command()
@click.argument("code_path", type=click.Path(exists=True))
@click.option("--format", "-f", default="markdown", type=click.Choice(["markdown", "latex", "html", "rst"]))
@click.option("--output", "-o", type=click.Path(), default=None)
def docs(code_path, format, output):
    """Generate code documentation."""
    registry = SkillRegistry()
    skill = registry.load("code_documentation")
    config = SkillConfig(skill_name="code_documentation", input_path=code_path, output_path=output, params={"format": format})
    result = skill.execute(config)
    click.echo(f"\n  {'succeed' if result.success else 'fail'} {result.summary}")


@main.command()
def interactive():
    """Start interactive agent session."""
    from .agent import InteractiveAgent
    agent = InteractiveAgent()
    agent.start()


if __name__ == "__main__":
    main()
