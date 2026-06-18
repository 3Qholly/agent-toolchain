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
from .schemas import SkillConfig, extract_json, get_session_output_dir

console = Console()


class IntentParser:
    """LLM-first intent parser with keyword fallback.

    Parses natural language into a list of skill execution steps.
    Supports compound requests: "review this paper AND verify its algorithm"
    """

    # Fallback keyword patterns (used when LLM unavailable)
    _SKILL_KEYWORDS = {
        "academic_paper_review": ["review", "paper review", "review paper", "审阅", "审稿", "论文审阅", "论文评审", "评价论文", "分析论文", "阅读论文", "读论文", "看论文", "评估论文", "给出审稿意见"],
        "algorithm_extraction": ["extract algorithm", "algorithm extraction", "extract", "提取算法", "算法提取", "抽取算法", "提炼算法", "整理算法", "生成matlab", "生成 matlab", "生成代码", "生成源码", "写代码", "转成代码", "还原算法"],
        "algorithm_verification": ["verify algorithm", "reproduce", "verify", "reproduce paper", "复现", "重现", "验证算法", "算法验证", "算法复现", "完整复现", "论文复现", "复现实验", "重现实验", "跑通流程", "验证代码", "本地验证"],
        "matlab_runner": ["run matlab", "run simulation", "simulation", "运行matlab", "运行 matlab", "打开matlab", "打开 matlab", "调用matlab", "调用 matlab", "运行仿真", "跑仿真", "执行仿真", "跑实验", "执行实验"],
        "simulation_analysis": ["analyze simulation", "simulation analysis", "analyze results", "rmse", "分析仿真", "分析结果", "结果分析", "指标分析", "计算指标", "统计指标", "误差分析", "性能分析"],
        "chart_visualization": ["chart", "plot", "cdf", "heatmap", "boxplot", "bar chart", "line chart", "scatter", "画图", "绘图", "出图", "图表", "生成图", "生成图片", "结果图", "可视化", "热力图", "箱线图", "折线图", "散点图", "误差图", "cdf图"],
        "data_analysis": ["analyze data", "data analysis", "outlier", "statistics", "数据分析", "统计分析", "异常检测"],
        "code_documentation": ["documentation", "docs", "generate docs", "代码文档", "生成文档", "文档化"],
        "deep_research": ["research", "survey", "literature", "trend", "调研", "文献综述", "文献调研", "趋势分析", "深度研究"],
        "word_report": ["report", "word report", "compile report", "generate report", "报告", "word报告", "word 报告", "生成报告", "输出报告", "输出结果", "结果输出", "整理结果", "汇总结果", "最终报告", "导出word", "导出 word"],
    }

    _CHART_TYPE_MAP = {
        "cdf": "cdf", "rmse": "rmse_vs_snr", "snr": "rmse_vs_snr",
        "heatmap": "heatmap", "boxplot": "boxplot",
        "bar": "bar", "line": "line", "scatter": "scatter",
        "热力图": "heatmap", "箱线图": "boxplot", "柱状图": "bar",
        "折线图": "line", "散点图": "scatter", "误差分布": "cdf",
    }

    _FULL_PIPELINE_KEYWORDS = [
        "整套流程", "一整套流程", "完整流程", "全套流程", "全流程",
        "完整处理", "全部流程", "完整任务", "整套任务", "完整执行",
        "从头到尾", "端到端", "一站式", "完成流程", "整个流程",
        "跑完整套", "运行整套", "执行整套", "跑完全套", "运行全套",
        "一键处理", "一键运行", "一键复现", "自动处理", "自动运行",
        "自动完成", "全部跑完", "全部执行", "跑完所有", "完成所有",
        "从论文到报告", "从论文到代码", "从论文到结果", "从论文到图表",
    ]

    _FULL_PIPELINE_VERBS = [
        "复现", "重现", "验证", "仿真", "实验", "跑通", "运行",
        "执行", "完成", "输出", "生成", "整理", "汇总",
    ]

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

        full_steps = self._full_pipeline_parse(text)
        if full_steps:
            return full_steps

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
            steps = extract_json(resp.content, expect="array")
            if isinstance(steps, list) and len(steps) > 0:
                return steps
        except Exception:
            pass
        return []

    def _full_pipeline_parse(self, text: str) -> list[dict]:
        """Recognize broad Chinese requests such as 'finish the whole workflow'."""
        text_lower = text.lower()
        wants_full_pipeline = any(kw in text_lower for kw in self._FULL_PIPELINE_KEYWORDS)
        mentions_workflow = "流程" in text_lower
        mentions_paper = any(kw in text_lower for kw in ["论文", "paper", "文章", "文献", "这篇"])
        wants_output = any(kw in text_lower for kw in ["输出", "结果", "报告", "整理", "生成", "运行", "执行", "完成", "跑"])
        wants_reproduce_paper = mentions_paper and any(kw in text_lower for kw in ["复现", "重现", "验证", "仿真", "实验", "跑通"])
        wants_all_actions = sum(1 for kw in self._FULL_PIPELINE_VERBS if kw in text_lower) >= 2
        wants_one_click = any(kw in text_lower for kw in ["一键", "自动", "全部", "所有", "完整", "整套", "全套"])
        wants_algorithm_extraction = any(kw in text_lower for kw in ["提取", "抽取", "提炼", "还原算法", "生成代码", "生成matlab", "生成 matlab"])
        has_pipeline_pair = (
            any(kw in text_lower for kw in ["审阅", "审稿", "阅读", "评审", "分析论文"])
            and any(kw in text_lower for kw in ["提取", "复现", "验证", "仿真", "画图", "报告", "输出"])
        ) or (
            wants_algorithm_extraction
            and any(kw in text_lower for kw in ["复现", "验证", "仿真", "运行", "报告", "输出"])
        )

        if not (
            wants_full_pipeline
            or (mentions_workflow and wants_output)
            or (mentions_paper and (wants_one_click or wants_all_actions or wants_reproduce_paper))
            or has_pipeline_pair
            or (mentions_paper and wants_output and ("审阅" in text_lower or "review" in text_lower))
        ):
            return []

        return [
            {
                "skill": "academic_paper_review",
                "params": {"review_standard": "ieee"},
                "needs_file": True,
                "description": "审阅论文",
            },
            {
                "skill": "algorithm_extraction",
                "params": {},
                "needs_file": True,
                "description": "提取论文算法并生成代码",
            },
            {
                "skill": "algorithm_verification",
                "params": {"project_dir": "agent_verify"},
                "needs_file": True,
                "description": "复现与验证算法",
            },
            {
                "skill": "chart_visualization",
                "params": {"chart_type": "cdf"},
                "needs_file": False,
                "description": "生成结果图表",
            },
            {
                "skill": "word_report",
                "params": {"title": "Agent Research Report", "aggregate": True},
                "needs_file": False,
                "description": "整理输出报告",
            },
        ]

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

        # Create per-session output directory under outputs/
        session_dir = get_session_output_dir("agent")
        console.print(f"  [dim]Output directory: {session_dir}[/dim]")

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
                # Use session directory as project_dir
                params["project_dir"] = str(session_dir)
                console.print(f"  [dim]Project: {params['project_dir']}[/dim]")
            elif skill_name == "deep_research":
                if "query" not in params:
                    params["query"] = Prompt.ask("Research topic")
                params.setdefault("output_path", str(session_dir))
            # All other skills: default output_path to session_dir
            if "output_path" not in params and skill_name not in ("academic_paper_review", "algorithm_verification"):
                params["output_path"] = str(session_dir)

            output_path = params.pop("output_path", None)
            config = SkillConfig(
                skill_name=skill_name,
                input_path=str(input_path),
                output_path=output_path,
                params=params,
            )

            console.print()
            try:
                skill = self.registry.load(skill_name)
                result = skill.execute(config)
                self._show_result(result)

                # Pass output as input to next step if applicable
                if result.success and result.output_path:
                    # extraction -> verification: pass generated .m files
                    if skill_name == "algorithm_extraction" and result.artifacts:
                        m_files = [a for a in result.artifacts if a.endswith(".m")]
                        if m_files:
                            self._last_extraction_artifacts = m_files
                    # verification -> simulation_analysis: pass output dir
                    elif skill_name == "algorithm_verification":
                        self._last_verify_dir = result.output_path

                # Feed previous step's output into next step
                if i + 1 < len(steps):
                    next_skill = steps[i + 1]["skill"]
                    next_params = steps[i + 1].get("params", {})
                    # extraction -> verification: pass .m files so verification reuses them
                    if next_skill == "algorithm_verification" and hasattr(self, "_last_extraction_artifacts"):
                        next_params["matlab_files"] = ";".join(self._last_extraction_artifacts)
                        steps[i + 1]["params"] = next_params
                    # verification -> simulation_analysis: pass result dir
                    elif next_skill == "simulation_analysis" and hasattr(self, "_last_verify_dir"):
                        if not steps[i + 1].get("needs_file", True):
                            steps[i + 1]["needs_file"] = True
                        # Use verification output as input for analysis
                        if not input_path and self._last_verify_dir:
                            input_path = self._last_verify_dir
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
