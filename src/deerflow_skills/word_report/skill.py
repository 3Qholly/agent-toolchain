"""
Word Report Generation Skill
Compiles all analysis results into a formatted Word document.
Can auto-discover and aggregate results from other skills.
"""

import glob
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from ..registry import SkillBase, SkillConfig, SkillResult

console = Console()


class WordReportSkill(SkillBase):
    """Compile research results into a formatted Word (.docx) document.

    Generates a complete research report including paper review,
    algorithm extraction, simulation results, performance metrics,
    and comparison analysis in a single Word document.

    Can auto-discover result files from other skills in a directory.
    """

    name: str = "word_report"
    description: str = (
        "Word报告生成 - 将所有分析结果整理成Word文档输出"
    )
    version: str = "1.1.0"
    supported_formats: list[str] = [".md", ".txt", ".json"]
    requires_llm: bool = False

    def execute(self, config: SkillConfig) -> SkillResult:
        with Progress(
            SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("收集分析结果...", total=None)

            # Try auto-discovery from results directory
            if config.params.get("aggregate", False):
                sections = self._aggregate_from_directory(config)
            else:
                sections = self._collect_sections(config)

            progress.update(task, description="生成Word文档...")
            output_path = self._generate_docx(sections, config)

            progress.update(task, description="✓ 报告生成完成")

        return SkillResult(
            success=True,
            output_path=output_path,
            summary=f"Word报告已生成 | {len(sections)} 个章节",
            metrics={"num_sections": float(len(sections))},
            artifacts=[output_path],
        )

    def _aggregate_from_directory(self, config: SkillConfig) -> list[dict[str, Any]]:
        """Auto-discover result files and aggregate into report sections."""
        input_path = Path(config.input_path) if config.input_path else Path(".")
        if not input_path.is_dir():
            input_path = input_path.parent

        sections = []
        title = config.params.get("title", "研究报告")
        author = config.params.get("author", "DeerFlow AI Agent")

        sections.append({
            "heading": title,
            "level": 0,
            "content": f"作者: {author}\n生成时间: {datetime.now():%Y-%m-%d %H:%M:%S}\n\n本报告由DeerFlow AI Agent工具链自动生成。",
        })

        # Find review reports
        review_files = list(input_path.glob("review_*.md"))
        if review_files:
            content_parts = []
            for f in review_files[:3]:
                try:
                    text = f.read_text(encoding="utf-8", errors="replace")
                    content_parts.append(text[:3000])
                except Exception:
                    pass
            sections.append({
                "heading": "一、论文分析",
                "level": 1,
                "content": "\n\n".join(content_parts) if content_parts else "未找到论文分析结果。",
            })

        # Find algorithm reports
        algo_files = list(input_path.glob("algo_report*.md"))
        if algo_files:
            content_parts = []
            for f in algo_files[:3]:
                try:
                    text = f.read_text(encoding="utf-8", errors="replace")
                    content_parts.append(text[:3000])
                except Exception:
                    pass
            sections.append({
                "heading": "二、算法提取",
                "level": 1,
                "content": "\n\n".join(content_parts) if content_parts else "未找到算法提取结果。",
            })

        # Find simulation reports
        sim_files = list(input_path.glob("matlab_report_*.md"))
        if sim_files:
            content_parts = []
            for f in sim_files[:3]:
                try:
                    text = f.read_text(encoding="utf-8", errors="replace")
                    content_parts.append(text[:3000])
                except Exception:
                    pass
            sections.append({
                "heading": "三、仿真结果",
                "level": 1,
                "content": "\n\n".join(content_parts) if content_parts else "未找到仿真结果。",
            })

        # Find research reports
        research_files = list(input_path.glob("research_*.md"))
        if research_files:
            content_parts = []
            for f in research_files[:3]:
                try:
                    text = f.read_text(encoding="utf-8", errors="replace")
                    content_parts.append(text[:3000])
                except Exception:
                    pass
            sections.append({
                "heading": "四、深度研究",
                "level": 1,
                "content": "\n\n".join(content_parts) if content_parts else "未找到深度研究结果。",
            })

        # Also check subdirectories
        for subdir in input_path.iterdir():
            if subdir.is_dir():
                sub_review = list(subdir.glob("review_*.md"))
                sub_algo = list(subdir.glob("algo_report*.md"))
                sub_sim = list(subdir.glob("matlab_report_*.md"))
                for f_list in [sub_review, sub_algo, sub_sim]:
                    for f in f_list:
                        try:
                            text = f.read_text(encoding="utf-8", errors="replace")
                        except Exception:
                            pass

        if len(sections) == 1:
            sections.append({
                "heading": "说明",
                "level": 1,
                "content": "未在当前目录发现其他 skill 的输出文件。请先运行 paper_review、algorithm_extraction、matlab_runner 等技能生成结果。",
            })

        return sections

    def _collect_sections(self, config: SkillConfig) -> list[dict[str, Any]]:
        """Collect report sections from config params or input files."""
        sections = []

        if "sections" in config.params:
            return config.params["sections"]

        input_path = Path(config.input_path) if config.input_path else None
        if input_path and input_path.exists() and input_path.suffix == ".json":
            import json
            with open(input_path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return data
            if "sections" in data:
                return data["sections"]

        # Try auto-discovery first
        if config.params.get("aggregate", True):
            auto_sections = self._aggregate_from_directory(config)
            if len(auto_sections) > 1:
                return auto_sections

        # Default sections
        title = config.params.get("title", "WSN定位算法研究报告")
        author = config.params.get("author", "DeerFlow AI Agent")

        sections = [
            {
                "heading": title,
                "level": 0,
                "content": f"作者: {author}\n生成时间: {datetime.now():%Y-%m-%d %H:%M:%S}\n\n本报告由DeerFlow AI Agent工具链自动生成。",
            },
            {
                "heading": "一、论文分析",
                "level": 1,
                "content": "请先运行 paper_review 技能生成论文分析结果。\n使用: python -m deerflow_skills.cli review <paper.pdf>",
            },
            {
                "heading": "二、算法提取",
                "level": 1,
                "content": "请先运行 algorithm_extraction 技能提取算法。\n使用: python -m deerflow_skills.cli extract-algorithm <paper.pdf>",
            },
            {
                "heading": "三、仿真结果",
                "level": 1,
                "content": "请先运行 matlab_runner 技能执行仿真。\n使用: python -m deerflow_skills.cli run-matlab <simulation.m>",
            },
            {
                "heading": "四、深度研究",
                "level": 1,
                "content": "请先运行 deep_research 技能检索文献。\n使用: python -m deerflow_skills.cli research -q 'your query'",
            },
        ]
        return sections

    def _generate_docx(
        self, sections: list[dict[str, Any]], config: SkillConfig
    ) -> str:
        """Generate .docx using python-docx, fallback to .md if unavailable."""
        output_path = config.output_path
        title = config.params.get("title", "research_report")
        safe_title = re.sub(r'[^\w\s-]', '', title).strip()[:50] or "report"
        if not output_path:
            out_path = Path(f"{safe_title}_{datetime.now():%Y%m%d_%H%M%S}.docx")
        else:
            out_path = Path(output_path)
            # If output_path is a directory, put report file inside it
            if out_path.is_dir() or (not out_path.suffix):
                out_path.mkdir(parents=True, exist_ok=True)
                out_path = out_path / f"{safe_title}_{datetime.now():%Y%m%d_%H%M%S}.docx"

        try:
            from docx import Document
            from docx.shared import Inches, Pt, Cm, RGBColor
            from docx.enum.text import WD_ALIGN_PARAGRAPH

            doc = Document()

            style = doc.styles["Normal"]
            font = style.font
            font.name = "Times New Roman"
            font.size = Pt(11)

            for section_data in sections:
                heading = section_data.get("heading", "")
                level = section_data.get("level", 1)
                content = section_data.get("content", "")

                if heading:
                    if level == 0:
                        h = doc.add_heading(heading, level=0)
                        h.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    else:
                        doc.add_heading(heading, level=min(level, 3))

                if content:
                    for paragraph_text in content.split("\n"):
                        paragraph_text = paragraph_text.strip()
                        if not paragraph_text:
                            continue

                        if paragraph_text.startswith("## "):
                            doc.add_heading(paragraph_text[3:], level=2)
                        elif paragraph_text.startswith("### "):
                            doc.add_heading(paragraph_text[4:], level=3)
                        elif paragraph_text.startswith("```"):
                            continue
                        elif paragraph_text.startswith("- "):
                            p = doc.add_paragraph(paragraph_text[2:], style="List Bullet")
                        elif "|" in paragraph_text and paragraph_text.count("|") > 2:
                            if not all(c in "|-: " for c in paragraph_text):
                                doc.add_paragraph(paragraph_text)
                        elif paragraph_text.startswith("**") and paragraph_text.endswith("**"):
                            p = doc.add_paragraph()
                            run = p.add_run(paragraph_text[2:-2])
                            run.bold = True
                        else:
                            doc.add_paragraph(paragraph_text)

                doc.add_paragraph()

            doc.add_paragraph("-" * 40)
            footer_p = doc.add_paragraph()
            footer_run = footer_p.add_run(
                f"本报告由 DeerFlow AI Agent 工具链自动生成 | {datetime.now():%Y-%m-%d %H:%M:%S}"
            )
            footer_run.font.size = Pt(8)
            footer_run.font.color.rgb = RGBColor(128, 128, 128)

            doc.save(str(out_path))
            console.print(f"\n  📄 Word报告已保存至: [bold green]{out_path}[/bold green]")

        except ImportError:
            md_path = out_path.with_suffix(".md")
            md_content = self._generate_markdown(sections, config)
            md_path.write_text(md_content, encoding="utf-8")
            console.print(f"  [yellow]⚠ python-docx未安装，已保存为Markdown格式[/yellow]")
            console.print(f"  📄 报告已保存至: [bold green]{md_path}[/bold green]")
            return str(md_path)

        except Exception as e:
            md_path = out_path.with_suffix(".md")
            md_content = self._generate_markdown(sections, config)
            md_path.write_text(md_content, encoding="utf-8")
            console.print(f"  [yellow]⚠ Word生成失败 ({e})，已保存为Markdown格式[/yellow]")
            return str(md_path)

        return str(out_path)

    def _generate_markdown(
        self, sections: list[dict[str, Any]], config: SkillConfig
    ) -> str:
        md = f"""# 研究报告

**生成时间**: {datetime.now():%Y-%m-%d %H:%M:%S}
**生成工具**: DeerFlow AI Agent 工具链 v{self.version}

---

"""
        for section in sections:
            heading = section.get("heading", "")
            level = section.get("level", 1)
            content = section.get("content", "")

            if heading:
                if level == 0:
                    md += f"# {heading}\n\n"
                else:
                    md += f"{'#' * (level + 1)} {heading}\n\n"

            if content:
                md += content + "\n\n"

            md += "---\n\n"

        md += f"\n*本报告由 DeerFlow AI Agent 工具链自动生成 ({datetime.now():%Y-%m-%d %H:%M:%S})*\n"
        return md