"""
DeerFlow Interactive Agent - LLM-powered natural language understanding.
Supports multi-step compound requests like "review AND verify".
"""

import json
import re
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.prompt import Prompt, Confirm

from .registry import SkillRegistry
from .schemas import SkillConfig

console = Console()


class IntentParser:
    """LLM-first intent parser with keyword fallback.

    Parses natural language into a list of skill execution steps.
    Supports compound requests: "review this paper AND verify its algorithm"
    """

    # Fallback keyword patterns (used when LLM unavailable)
    _SKILL_KEYWORDS = {
        "academic_paper_review": ["review", "paper review", "review paper"],
        "algorithm_extraction": ["extract algorithm", "algorithm extraction", "extract"],
        "algorithm_verification": ["verify algorithm", "reproduce", "verify", "reproduce paper", "reproduce"],
        "matlab_runner": ["run matlab", "run simulation", "simulation"],
        "simulation_analysis": ["analyze simulation", "simulation analysis", "analyze results", "rmse"],
        "chart_visualization": ["chart", "plot", "cdf", "heatmap", "boxplot", "bar chart", "line chart", "scatter"],
        "data_analysis": ["analyze data", "data analysis", "outlier", "statistics"],
        "code_documentation": ["documentation", "docs", "generate docs"],
        "deep_research": ["research", "survey", "literature", "trend"],
        "word_report": ["report", "word report", "compile report", "generate report"],
    }

    _CHART_TYPE_MAP = {
        "cdf": "cdf", "rmse": "rmse_vs_snr", "snr": "rmse_vs_snr",
        "heatmap": "heatmap", "boxplot": "boxplot",
        "bar": "bar", "line": "line", "scatter": "scatter",
    }

    # Skills that don''t need input files
    NO_FILE_SKILLS = {"chart_visualization", "data_analysis", "deep_research", "word_report"}

    def parse_multi(self, user_input: str) -> list[dict]:
        """Parse user message into a list of execution steps.

        Each step: {"skill": str, "params": dict, "needs_file": bool, "description": str}
        Returns empty list if nothing recognized.
        """
        text = user_input.strip()
        if not text:
            return []

        # Try LLM-based parsing first
        llm_steps = self._llm_parse(text)
        if llm_steps:
            return llm_steps

        # Fallback: keyword-based multi-intent matching
        return self._keyword_parse(text)

    def _llm_parse(self, text: str) -> list[dict]:
        """Use LLM to parse natural language into skill execution steps."""
        try:
            from .llm_interface import get_llm
            llm = get_llm()
            if not llm.is_available:
                return []
        except Exception:
            return []

        skills_desc = "\n".join(
            f"- {name}: needs_file={"yes" if name not in self.NO_FILE_SKILLS else "no"}, params={{"
            + ("review_standard" if name == "academic_paper_review" else
               "project_dir" if name == "algorithm_verification" else
               "chart_type" if name == "chart_visualization" else
               "query" if name == "deep_research" else
               "threshold" if name == "simulation_analysis" else "")
            + "}}"
            for name in self._SKILL_KEYWORDS
        )

        system = """You are a task planner for a research toolchain. Parse the user''s natural language into a SEQUENCE of skill execution steps.

RULES:
1. If the user says "A then B" or "A and B" or "A, then B", output TWO steps in order.
2. If the user only describes one task, output ONE step.
3. Each step must have: skill (exact name from list), params (dict), needs_file (bool), description (brief Chinese label).
4. DO NOT invent skills. Only use skills from the list below.
5. Output ONLY valid JSON array."""

        user = f"""Available skills:
{skills_desc}

User message: {text}

Output a JSON array of steps. Example format:
[
  {{"skill": "academic_paper_review", "params": {{"review_standard": "ieee"}}, "needs_file": true, "description": "review the paper"}},
  {{"skill": "algorithm_verification", "params": {{"project_dir": "my_project"}}, "needs_file": true, "description": "verify the algorithm"}}
]
Output ONLY the JSON array."""

        try:
            resp = llm.chat(system, user, temperature=0.1, max_tokens=1024)
            ct = resp.content
            ct = ct[ct.find("["):ct.rfind("]")+1]
            steps = json.loads(ct)
            if isinstance(steps, list) and len(steps) > 0:
                return steps
        except Exception:
            pass
        return []

    def _keyword_parse(self, text: str) -> list[dict]:
        """Keyword-based fallback: detect multiple skills in order of appearance."""
        text_lower = text.lower()
        found = []

        for skill_name, keywords in self._SKILL_KEYWORDS.items():
            for kw in keywords:
                idx = text_lower.find(kw.lower())
                if idx >= 0:
                    found.append({
                        "skill": skill_name,
                        "keyword": kw,
                        "position": idx,
                    })
                    break

        if not found:
            return []

        # Sort by position in text (preserve user''s intended order)
        found.sort(key=lambda x: x["position"])

        steps = []
        seen_skills = set()
        for f in found:
            if f["skill"] in seen_skills:
                continue
            seen_skills.add(f["skill"])

            params = {}
            if f["skill"] == "chart_visualization":
                for cn, ct in self._CHART_TYPE_MAP.items():
                    if cn in text_lower:
                        params["chart_type"] = ct
                        break
            elif f["skill"] == "deep_research":
                params["query"] = text
            elif f["skill"] == "algorithm_verification":
                params["project_dir"] = "paper_verify"

            steps.append({
                "skill": f["skill"],
                "params": params,
                "needs_file": f["skill"] not in self.NO_FILE_SKILLS,
                "description": f["keyword"],
            })

        return steps


class InteractiveAgent:
    """Interactive agent with LLM-powered multi-step execution."""

    def __init__(self):
        self.registry = SkillRegistry()
        self.parser = IntentParser()
        self._last_file_path = None  # Remember file across steps

    def start(self):
        self._show_welcome()
        while True:
            try:
                user_input = Prompt.ask("\n[bold cyan]DeerFlow[/bold cyan]")
            except (KeyboardInterrupt, EOFError):
                console.print("\n[dim]Goodbye.[/dim]")
                break
            if not user_input or not user_input.strip():
                continue
            text = user_input.strip()
            if text.lower() in ("quit", "exit", "q"):
                break
            if text.lower() in ("help", "h"):
                self._show_help()
                continue
            if text.lower() in ("list", "ls"):
                self._show_skills()
                continue

            steps = self.parser.parse_multi(text)
            if not steps:
                console.print("[yellow]Sorry, I couldn''t understand. Try something like:[/yellow]")
                console.print("[dim]  'review this paper'[/dim]")
                console.print("[dim]  'verify the algorithm in paper.pdf'[/dim]")
                console.print("[dim]  'review the paper AND verify its algorithm'[/dim]")
                continue

            self._execute_chain(steps)

    def _execute_chain(self, steps: list[dict]):
        """Execute a chain of skill steps sequentially."""
        if len(steps) > 1:
            descs = " -> ".join(s.get("description", s["skill"]) for s in steps)
            console.print(Panel(f"[bold cyan]Multi-step plan:[/bold cyan] {descs}", border_style="cyan"))

        shared_file = self._last_file_path

        for i, step in enumerate(steps):
            skill_name = step["skill"]
            params = step.get("params", {})

            if len(steps) > 1:
                console.print(f"\n[bold]Step {i+1}/{len(steps)}: {step.get('description', skill_name)}[/bold]")

            # Ask for file if needed
            input_path = ""
            if step.get("needs_file", True) and skill_name not in self.parser.NO_FILE_SKILLS:
                if shared_file:
                    use_shared = Confirm.ask(
                        f"Use the same file ([cyan]{Path(shared_file).name}[/cyan])?",
                        default=True
                    )
                    if use_shared:
                        input_path = shared_file
                    else:
                        input_path = self._ask_file(skill_name)
                else:
                    input_path = self._ask_file(skill_name)

                if not input_path:
                    console.print("[dim]Skipping (no file).[/dim]")
                    continue
                shared_file = input_path
                self._last_file_path = input_path

            # Skill-specific params
            if skill_name == "academic_paper_review":
                if "review_standard" not in params:
                    params["review_standard"] = Prompt.ask(
                        "Review standard", default="ieee",
                        choices=["ieee", "acm", "springer", "general"]
                    )
            elif skill_name == "chart_visualization":
                if "chart_type" not in params:
                    params["chart_type"] = Prompt.ask(
                        "Chart type", default="cdf",
                        choices=["cdf", "rmse_vs_snr", "heatmap", "boxplot", "bar", "line", "scatter"]
                    )
            elif skill_name == "algorithm_verification":
                if "project_dir" not in params:
                    params["project_dir"] = Prompt.ask(
                        "[bold cyan]Project folder name[/bold cyan]",
                        default="paper_verify"
                    )
                console.print(f"  [dim]Project: {params['project_dir']}[/dim]")
            elif skill_name == "deep_research":
                if "query" not in params:
                    params["query"] = Prompt.ask("Research topic")

            config = SkillConfig(
                skill_name=skill_name,
                input_path=str(input_path),
                params=params,
            )

            console.print()
            try:
                skill = self.registry.load(skill_name)
                result = skill.execute(config)
                self._show_result(result)

                # Pass output as input to next step if applicable
                if result.success and result.output_path:
                    # For verification, the output is the project dir with .m files
                    pass
            except Exception as e:
                console.print(f"[bold red]Error in step {i+1}: {e}[/bold red]")
                if not Confirm.ask("Continue with next step?", default=True):
                    break

        if len(steps) > 1:
            console.print(f"\n[bold green]All {len(steps)} steps completed![/bold green]")

    def _ask_file(self, skill_name: str) -> str:
        """Ask user for a file path."""
        path_str = Prompt.ask("[cyan]File path[/cyan]")
        if not path_str:
            return ""
        p = Path(path_str.strip())
        if not p.exists():
            console.print(f"[red]File not found: {p}[/red]")
            return ""
        return str(p)

    def _show_result(self, result):
        if result.success:
            console.print(Panel(f"[bold green]{result.summary}[/bold green]", title="OK", border_style="green"))
            if result.output_path:
                console.print(f"  [dim]Output: {result.output_path}[/dim]")
            if result.artifacts:
                for a in result.artifacts[:5]:
                    console.print(f"  [dim]File: {a}[/dim]")
        else:
            console.print(Panel(f"[bold red]{result.summary}[/bold red]", title="FAIL", border_style="red"))
            for err in result.errors:
                console.print(f"  [red]{err}[/red]")

    def _show_welcome(self):
        banner = Text()
        banner.append("DeerFlow ", style="bold cyan")
        banner.append("Agent Toolchain", style="bold white")
        banner.append("\n")
        banner.append("LLM-powered multi-step execution", style="dim")
        console.print(Panel(banner, border_style="cyan", padding=(1, 2)))
        self._show_skills()
        console.print("[dim]Describe what you need. Multi-step OK. Type help, quit.[/dim]")

    def _show_skills(self):
        table = Table(title="Skills", show_lines=False)
        table.add_column("Skill", style="bold cyan")
        table.add_column("Description")
        for s in self.registry.list_skills():
            table.add_row(s["name"], s["description"])
        console.print(table)

    def _show_help(self):
        help_text = """
[bold cyan]Single tasks:[/bold cyan]
  "review paper.pdf"
  "extract algorithm from paper.pdf"
  "verify algorithm in paper.pdf"
  "run simulation.m"
  "plot CDF from data.npz"
  "analyze data.csv"
  "research WSN localization"
  "generate word report"

[bold cyan]Multi-step (compound):[/bold cyan]
  "review this paper AND then verify its algorithm"
  "extract algorithm then run simulation then analyze results"
  "review the paper, then extract its algorithms, then generate a report"

[bold cyan]Commands:[/bold cyan]
  help, list, quit
"""
        console.print(Panel(help_text, title="Help", border_style="cyan"))
