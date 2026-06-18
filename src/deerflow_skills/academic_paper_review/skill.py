"""
Academic Paper Review Skill
Automated academic paper review for wireless communication papers.
Extracts core ideas, analyzes strengths/weaknesses, and identifies algorithms.
Uses real PDF text extraction via PyPDF2.
"""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from ..registry import SkillBase, SkillConfig, SkillResult
from deerflow_skills.schemas import PaperReviewResult, ReviewStandard
from ..pdf_utils import (
    extract_pdf_text, extract_abstract, extract_keywords,
    detect_sections, count_math_expressions, detect_algorithm_mentions,
)

console = Console()


class AcademicPaperReviewSkill(SkillBase):
    """Automated academic paper review for wireless communications.

    Extracts core ideas, evaluates technical depth, experimental quality,
    clarity, and novelty. Also identifies algorithms described in the paper
    and analyzes their characteristics.
    """

    name: str = "academic_paper_review"
    description: str = (
        "论文学术审阅 - 提取中心思想、评估优缺点、识别算法方法"
    )
    version: str = "1.2.0"
    supported_formats: list[str] = [".pdf", ".tex", ".md", ".txt"]
    requires_llm: bool = True

    _CRITERIA_WEIGHTS = {
        "technical_depth": 0.30,
        "experimental_quality": 0.25,
        "clarity": 0.20,
        "novelty": 0.25,
    }

    def execute(self, config: SkillConfig) -> SkillResult:
        if not self.validate_input(config):
            return SkillResult(success=False, errors=[f"Invalid input: {config.input_path}"])

        review_standard = config.params.get("review_standard", ReviewStandard.IEEE.value)

        with Progress(
            SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("读取论文文本...", total=None)
            input_path = Path(config.input_path)
            paper_content = extract_pdf_text(str(input_path))

            progress.update(task, description="提取摘要和关键词...")
            abstract = extract_abstract(paper_content)
            keywords = extract_keywords(paper_content)
            sections = detect_sections(paper_content)
            math_count = count_math_expressions(paper_content)
            algo_mentions = detect_algorithm_mentions(paper_content)

            # Try LLM-powered review first
            progress.update(task, description="LLM智能审阅...")
            llm_result = self._try_llm_review(paper_content, abstract, keywords, review_standard)

            if llm_result:
                progress.update(task, description="生成审阅报告...")
                review = llm_result
            else:
                progress.update(task, description="提取中心思想(规则)...")
                core_ideas = self._extract_core_ideas(paper_content, abstract, keywords)

                progress.update(task, description="提取算法...")
                algorithms = self._extract_algorithms(algo_mentions)

                progress.update(task, description="评估技术深度...")
                tech_score = self._evaluate_technical_depth(paper_content, math_count, algo_mentions)

                progress.update(task, description="检查实验质量...")
                exp_score = self._check_experimental_quality(paper_content, sections)

                progress.update(task, description="评估写作清晰度...")
                clarity_score = self._evaluate_clarity(paper_content, abstract, sections)

                progress.update(task, description="评估创新性...")
                novelty_score = self._evaluate_novelty(paper_content, algo_mentions)

                progress.update(task, description="生成审阅报告...")
                review = self._compile_review(
                    paper_content, tech_score, exp_score, clarity_score, novelty_score,
                    review_standard, core_ideas, algorithms,
                )

            output_path = self._save_review_report(review, config.output_path, input_path)

            progress.update(task, description="✓ 审阅完成")

        return SkillResult(
            success=True,
            output_path=output_path,
            summary=f"论文审阅完成 | 综合评分: {review.overall_score:.1f}/100 | 建议: {review.recommendation}",
            metrics={
                "overall_score": review.overall_score,
                "technical_depth": review.technical_depth,
                "experimental_quality": review.experimental_quality,
                "clarity": review.clarity,
                "novelty": review.novelty,
            },
            artifacts=[output_path],
        )

    def _try_llm_review(self, content: str, abstract: str, keywords: list, standard: str):
        """Try LLM-powered review, return PaperReviewResult or None on failure."""
        try:
            from deerflow_skills.llm_interface import get_llm
            llm = get_llm()
            if not llm.is_available:
                return None

            paper_text = content[:16000]
            kw_text = ", ".join(keywords[:15]) if keywords else "N/A"
            ab_text = abstract[:2000] if abstract else "N/A"

            system_prompt = self._build_deep_review_system_prompt()
            user_prompt = self._build_deep_review_user_prompt(paper_text, ab_text, kw_text, standard)

            response = llm.chat(system_prompt, user_prompt, temperature=0.4, max_tokens=8192)

            json_text = response.content
            json_text = re.sub(r'^```(?:json)?\s*', '', json_text)
            json_text = re.sub(r'\s*```$', '', json_text)

            data = json.loads(json_text)

            from deerflow_skills.schemas import PaperReviewResult
            return PaperReviewResult(
                overall_score=float(data.get("overall_score", 70)),
                technical_depth=float(data.get("technical_depth", 65)),
                experimental_quality=float(data.get("experimental_quality", 68)),
                clarity=float(data.get("clarity", 72)),
                novelty=float(data.get("novelty", 60)),
                strengths=data.get("strengths", []),
                weaknesses=data.get("weaknesses", []),
                recommendation=data.get("recommendation", "Minor Revision"),
                detailed_comments=data.get("detailed_comments", ""),
                title=data.get("title", ""),
                authors=data.get("authors", ""),
                research_problem=data.get("research_problem", ""),
                research_motivation=data.get("research_motivation", ""),
                methodology_breakdown=data.get("methodology_breakdown", ""),
                mathematical_core=data.get("mathematical_core", ""),
                experiment_setup=data.get("experiment_setup", ""),
                key_results=data.get("key_results", ""),
                contributions=data.get("contributions", []),
                limitations_paper=data.get("limitations_paper", []),
                limitations_observed=data.get("limitations_observed", []),
                key_references=data.get("key_references", []),
                reproducibility_assessment=data.get("reproducibility_assessment", ""),
                practical_value=data.get("practical_value", ""),
                future_directions=data.get("future_directions", []),
                critical_questions=data.get("critical_questions", []),
                reading_guide=data.get("reading_guide", ""),
            )
        except Exception as e:
            import logging
            logging.getLogger(__name__).info(f"LLM review failed, using rules: {e}")
            return None



    def _build_deep_review_system_prompt(self) -> str:
        return """You are a senior academic researcher with deep expertise in wireless communications, signal processing, and machine learning. Your task is NOT just to "review" a paper, but to READ it deeply and extract every useful piece of information for a reader who wants to truly understand this paper.

## Core Principle: Deep Reading, Not Surface Skimming

You must analyze the paper through MULTIPLE LENSES, each answering a specific question. Do not summarize generically. Be specific, concrete, and cite actual content from the paper.

## Output Format

Output a single JSON object with ALL the following fields. Every text field should be detailed and substantive (at least 2-3 sentences). Do not use placeholder text like "N/A" unless the information is genuinely absent.

{
  // === 1. BASIC META ===
  "title": "Full paper title",
  "authors": "Author names and affiliations",

  // === 2. PROBLEM & MOTIVATION ===
  "research_problem": "What specific problem does this paper solve? Be precise. Include the technical challenge, not just the domain. Example: 'The paper addresses the problem of robust source localization in mixed LOS/NLOS environments where unknown path-loss model parameters make traditional RSS-based methods unreliable.'",
  "research_motivation": "WHY is this problem important? What are the real-world consequences if unsolved? What gap in prior work does this fill? Cite limitations of existing approaches that the paper explicitly mentions.",

  // === 3. METHODOLOGY DEEP DIVE ===
  "methodology_breakdown": "A step-by-step breakdown of the proposed method. Walk through the pipeline: what are the inputs, what processing stages exist, what is the output. Explain the intuition behind each stage. If the method has phases (e.g., coarse estimation then refinement), describe each one.",
  "mathematical_core": "Explain the KEY mathematical formulations that are central to this paper. Do not just list equations - explain what each one means, why it was chosen, and how it connects to the problem. Focus on the 2-3 most important equations/formulations. Include the optimization objective, constraints, and key derivations.",

  // === 4. EXPERIMENT & EVALUATION ===
  "experiment_setup": "Describe in detail: (a) Datasets used (synthetic or real? sizes? parameters?), (b) Compared baselines/methods and why they were chosen, (c) Evaluation metrics and what each metric actually measures, (d) Hardware/software environment if mentioned, (e) Key parameter settings.",
  "key_results": "What are the TOP findings? Quantify them. For each key result, state: what was compared, what the numbers were, and what conclusion this supports. Do not just say 'method A outperforms method B' - say 'method A achieves 23% lower RMSE than method B at SNR=10dB, demonstrating robustness in noisy conditions'.",

  // === 5. CONTRIBUTIONS & INNOVATION ===
  "contributions": ["List each claimed contribution explicitly. For each one, note whether it is: (a) theoretical (new proof, bound, formulation), (b) algorithmic (new method, optimization), (c) experimental (new benchmark, dataset, insight), or (d) system-level (new architecture, framework). Be specific about WHAT is new."],

  // === 6. CRITICAL ANALYSIS ===
  "strengths": ["Specific, concrete strengths. Not 'good technical depth' but 'The paper provides a rigorous proof of convergence (Theorem 2) that bounds the estimation error under NLOS conditions, which is non-trivial because...'"],
  "weaknesses": ["Specific, actionable weaknesses. Not 'experiments could be better' but 'The experiments only use synthetic data with Gaussian noise; real-world RSS measurements often exhibit heavy-tailed noise distributions that may violate the model assumptions in Section III.'"],
  "limitations_paper": ["Limitations that the AUTHORS themselves acknowledge in the paper. Quote or paraphrase them."],
  "limitations_observed": ["Limitations YOU observe that the authors did NOT mention. These are your own critical insights. Think about: assumptions that may not hold, scalability concerns, missing ablation studies, unfair comparisons, overclaimed contributions."],
  "critical_questions": ["3-5 probing questions that a skeptical reader would ask. These should challenge the paper's assumptions or claims. Example: 'The algorithm assumes known anchor positions with zero error. How would localization accuracy degrade if anchor positions have GPS-level uncertainty (~5m)?'"],

  // === 7. REPRODUCIBILITY ===
  "reproducibility_assessment": "Could a competent researcher reproduce these results from the paper alone? What critical details are MISSING? What would need to be guessed? Consider: algorithm hyperparameters, random seeds, data generation process, evaluation protocol, code availability. Rate as: High / Medium / Low with justification.",

  // === 8. PRACTICAL VALUE ===
  "practical_value": "If someone wanted to USE this method in a real system today, what would they need? Consider: computational requirements, hardware constraints, data requirements, integration complexity, robustness to real-world conditions. Is this ready for practice or still theoretical?",
  "future_directions": ["Based on this paper, what are 3-5 promising next research directions? These should be non-obvious and grounded in the paper's limitations or unexplored implications."],

  // === 9. LITERATURE CONTEXT ===
  "key_references": ["List the 5-10 most important references cited in this paper. For each, briefly note WHY it was cited (baseline comparison, theoretical foundation, related work, etc.). Format: '[First Author, Year] Brief note on relevance'."],

  // === 10. READING GUIDE ===
  "reading_guide": "If someone has limited time, how should they read this paper? Suggest: which sections are essential, which can be skimmed, which figures/tables are most informative, and what prerequisite knowledge is needed.",

  // === 11. SCORES (still required) ===
  "overall_score": <0-100>,
  "technical_depth": <0-100>,
  "experimental_quality": <0-100>,
  "clarity": <0-100>,
  "novelty": <0-100>,
  "recommendation": "Accept" | "Minor Revision" | "Major Revision" | "Reject",
  "detailed_comments": "A comprehensive markdown summary in Chinese that integrates ALL the above analysis into a coherent, readable narrative. This should be the most detailed field - think of it as a standalone deep reading report."
}

## Critical Rules
1. Every text field must contain SUBSTANTIVE content (not one-liners).
2. Be SPECIFIC: cite equation numbers, figure numbers, section numbers, specific parameter values, specific metric numbers.
3. Be HONEST: if something is weak, say so clearly. Do not praise mediocre work.
4. Think like a researcher who is deciding whether to build on this work.
5. Output ONLY the JSON object, no other text."""

    def _build_deep_review_user_prompt(self, paper_text: str, abstract: str, keywords: str, standard: str) -> str:
        return f"""Perform a DEEP, multi-dimensional reading of the following paper. Answer every question in the system prompt with specific, concrete analysis.

=== PAPER METADATA ===
Keywords: {keywords}
Abstract: {abstract}

=== FULL PAPER CONTENT ===
{paper_text}

=== INSTRUCTIONS ===
Review standard: {standard.upper()}

Remember:
- Read the paper as if you need to present it to your research group tomorrow.
- Extract not just what the paper SAYS, but what it IMPLIES.
- Every field in the JSON must have substantial, specific content.
- Cite specific sections, equations, figures, and numbers from the paper.
- Output ONLY valid JSON, no markdown wrapping."""

    def _extract_core_ideas(self, content: str, abstract: str = "", keywords: list = None) -> dict:
        keywords = keywords or []
        text_lower = content.lower()

        problem_keywords = [
            "localization", "positioning", "tracking", "detection",
            "estimation", "identification", "classification", "prediction",
            "synchronization", "channel estimation", "resource allocation",
        ]
        method_keywords = [
            "weighted least squares", "semidefinite programming", "convex optimization",
            "gradient descent", "deep learning", "neural network", "reinforcement learning",
            "Kalman filter", "particle filter", "maximum likelihood",
            "compressed sensing", "l1-norm", "sparse", "robust",
        ]

        found_problem = [k for k in problem_keywords if k in text_lower]
        found_method = [k for k in method_keywords if k in text_lower]

        if abstract:
            innovation = abstract[:300]
        elif found_method:
            innovation = f"基于{'、'.join(found_method[:3])}的方法"
        else:
            innovation = "待进一步分析"

        return {
            "problem": found_problem[0] if found_problem else "wireless communication",
            "method": "、".join(found_method[:3]) if found_method else "optimization-based method",
            "innovation": innovation,
            "application_domain": "wireless communications",
            "keywords": keywords,
        }

    def _extract_algorithms(self, algo_mentions: list = None) -> list[dict]:
        algo_mentions = algo_mentions or []
        type_map = {
            "wls": "linear", "sdp": "convex", "mle": "statistical",
            "gradient descent": "iterative", "gauss-newton": "iterative",
            "kalman": "sequential", "particle filter": "sequential",
            "convex optimization": "convex", "l1-norm": "sparse",
            "lasso": "sparse", "compressed sensing": "sparse",
            "deep learning": "deep_learning", "neural network": "deep_learning",
            "cnn": "deep_learning", "reinforcement learning": "deep_learning",
            "federated learning": "distributed",
        }
        complexity_map = {
            "linear": "O(n^2)", "convex": "O(n^{3.5}) ~ O(n^4)",
            "iterative": "O(kn^2)", "sequential": "O(n^2)",
            "sparse": "O(kn)", "deep_learning": "O(mn^2)",
            "statistical": "O(n^3)", "distributed": "O(n^2/k)",
        }

        algorithms = []
        for item in algo_mentions[:6]:
            kw_lower = item["keyword"].lower()
            algo_type = type_map.get(kw_lower, "general")
            algorithms.append({
                "name": item["keyword"],
                "type": algo_type,
                "category": "detected",
                "complexity": complexity_map.get(algo_type, "N/A"),
                "mentions": item["mentions"],
            })

        if not algorithms:
            algorithms.append({
                "name": "未识别特定算法",
                "type": "general",
                "category": "unknown",
                "complexity": "N/A",
                "mentions": 0,
            })
        return algorithms

    def _evaluate_technical_depth(self, content: str, math_count: float = 0, algo_mentions: list = None) -> float:
        algo_mentions = algo_mentions or []
        technical_kws = [
            "convex", "optimization", "convergence", "theorem", "proof",
            "cramér-rao", "crlb", "fisher", "complexity", "bound",
            "nlos", "non-line-of-sight", "multipath", "fading",
            "rss", "toa", "tdoa", "aoa", "csi", "channel state",
            "mimo", "beamforming", "precoding", "ofdm",
        ]
        text_lower = content.lower()
        hits = sum(1 for kw in technical_kws if kw in text_lower)
        score = min(95, 40 + hits * 4 + math_count * 0.3 + len(algo_mentions) * 3)
        return max(20, score)

    def _check_experimental_quality(self, content: str, sections: dict = None) -> float:
        sections = sections or {}
        text_lower = content.lower()
        exp_kws = [
            "simulation", "experiment", "measurement", "snr", "rmse",
            "mse", "accuracy", "precision", "recall", "comparison",
            "benchmark", "dataset", "real-world", "implementation",
        ]
        hits = sum(1 for kw in exp_kws if kw in text_lower)
        has_experiment = "experiment" in sections or "simulation" in text_lower
        score = min(95, 35 + hits * 5 + (15 if has_experiment else 0))
        return max(20, score)

    def _evaluate_clarity(self, content: str, abstract: str = "", sections: dict = None) -> float:
        sections = sections or {}
        paragraph_breaks = content.count("\n\n")
        total_chars = max(len(content), 500)

        has_abstract = bool(abstract)
        has_intro = "introduction" in sections
        has_conc = "conclusion" in sections

        score = 50.0
        score += 10 if has_abstract else 0
        score += 8 if has_intro else 0
        score += 7 if has_conc else 0
        score += min(15, paragraph_breaks * 0.5)
        score += min(10, total_chars / 2000)
        return min(95, max(20, score))

    def _evaluate_novelty(self, content: str, algo_mentions: list = None) -> float:
        algo_mentions = algo_mentions or []
        text_lower = content.lower()
        novel_kws = [
            "novel", "propose", "new", "first", "original",
            "unlike", "improved", "enhanced",
            "robust", "secure", "efficient", "adaptive", "intelligent",
        ]
        hits = sum(1 for kw in novel_kws if kw in text_lower)
        score = min(95, 40 + hits * 4 + len(algo_mentions) * 2)
        return max(20, score)

    def _compile_review(
        self, content, tech, exp, clarity, novelty, standard, core_ideas, algorithms
    ) -> PaperReviewResult:
        overall = (
            tech * self._CRITERIA_WEIGHTS["technical_depth"]
            + exp * self._CRITERIA_WEIGHTS["experimental_quality"]
            + clarity * self._CRITERIA_WEIGHTS["clarity"]
            + novelty * self._CRITERIA_WEIGHTS["novelty"]
        )

        strengths = []
        weaknesses = []

        if tech >= 70:
            strengths.append("Technical depth is adequate with solid algorithm design and theoretical analysis")
        else:
            weaknesses.append("Technical depth needs strengthening; add more theoretical analysis and derivations")

        if exp >= 70:
            strengths.append("Experimental design is comprehensive with multi-dimensional performance evaluation")
        else:
            weaknesses.append("Experimental validation could be more thorough; add more scenarios and baselines")

        if clarity >= 70:
            strengths.append("Paper structure is clear with good readability")
        else:
            weaknesses.append("Some sections could improve organization and readability")

        if novelty >= 70:
            strengths.append("Proposed method shows innovation with clear differentiation from existing work")
        else:
            weaknesses.append("Novelty could be further strengthened against existing approaches")

        strengths.append("System model aligns well with practical communication scenarios")

        if overall >= 75:
            recommendation = "Accept"
        elif overall >= 60:
            recommendation = "Minor Revision"
        elif overall >= 40:
            recommendation = "Major Revision"
        else:
            recommendation = "Reject"

        # Build rule-based deep reading fields
        problem = core_ideas.get("problem", "") or "Wireless communication optimization problem"
        method = core_ideas.get("method", "") or "Optimization-based approach"
        innovation = core_ideas.get("innovation", "") or "Algorithmic improvement over baselines"
        app_domain = core_ideas.get("application_domain", "") or "Wireless communications"
        kw_list = core_ideas.get("keywords", [])
        kw_display = ", ".join(kw_list[:8]) if kw_list else "Not detected"

        algo_names = [a["name"] for a in algorithms] if algorithms else []
        algo_display = ", ".join(algo_names[:5]) if algo_names else "Not detected"

        return PaperReviewResult(
            overall_score=round(overall, 1),
            technical_depth=round(tech, 1),
            experimental_quality=round(exp, 1),
            clarity=round(clarity, 1),
            novelty=round(novelty, 1),
            strengths=strengths,
            weaknesses=weaknesses,
            recommendation=recommendation,
            detailed_comments=self._generate_detailed_comments(
                tech, exp, clarity, novelty, content, standard, core_ideas, algorithms
            ),
            title=core_ideas.get("title", ""),
            authors="",
            research_problem=problem,
            research_motivation=f"Improve performance in {app_domain} by addressing limitations of existing methods",
            methodology_breakdown=f"The paper proposes a {method} approach. Detected algorithms: {algo_display}. Keywords: {kw_display}.",
            mathematical_core=f"Mathematical expressions detected in text: {core_ideas.get('math_count', 0)} formulas. Core approach: {method}.",
            experiment_setup="(Rule-based mode: experiment details not deeply extracted. Configure an LLM API key for full deep reading.)",
            key_results="(Rule-based mode: results not extracted. Configure an LLM API key for quantitative analysis.)",
            contributions=[f"Proposed {method} for {app_domain}", f"Innovation: {innovation}"],
            limitations_paper=[],
            limitations_observed=["Rule-based analysis is limited. For comprehensive limitation detection, configure an LLM API key."],
            key_references=[],
            reproducibility_assessment="Unknown (rule-based mode cannot assess reproducibility)",
            practical_value=f"The {method} approach may be applicable to {app_domain} scenarios",
            future_directions=[],
            critical_questions=[],
            reading_guide=f"Focus on the methodology section describing {method}. Review the experimental results comparing against baselines.",
        )

    def _generate_detailed_comments(
        self, tech, exp, clarity, novelty, content, standard, core_ideas, algorithms
    ) -> str:
        algo_table = "\n".join(
            f"| {a['name']} | {a.get('type', 'N/A')} | {a.get('category', 'N/A')} | {a.get('complexity', 'N/A')} | {a.get('mentions', '')} |"
            for a in algorithms
        ) if algorithms else "| N/A | N/A | N/A | N/A | - |"

        kw_display = ", ".join(core_ideas.get("keywords", [])[:8]) or "未识别到关键词"

        return f"""## 详细评审意见

### 1. 中心思想 (基于论文文本分析)

**研究问题**: {core_ideas.get('problem', 'N/A')}

**方法**: {core_ideas.get('method', 'N/A')}

**创新点**: {core_ideas.get('innovation', 'N/A')}

**应用领域**: {core_ideas.get('application_domain', 'N/A')}

### 2. 技术深度 ({tech:.1f}/100)

通过分析论文中的技术关键词密度和数学推导规模评估技术深度。

### 3. 实验质量 ({exp:.1f}/100)

通过检测实验相关章节和性能评估指标评估实验验证的充分性。

### 4. 写作清晰度 ({clarity:.1f}/100)

通过分析论文的章节组织结构和摘要完整性评估写作质量。

### 5. 创新性 ({novelty:.1f}/100)

通过检测创新性表述和算法多样性评估原创贡献。

### 6. 算法识别

识别到的关键词: {kw_display}

| 算法 | 类型 | 类别 | 复杂度 | 提及次数 |
|------|------|------|--------|----------|
{algo_table}

### 总体评价

本评审基于论文文本的自动化分析生成，评分依据包括技术关键词密度、
数学推导规模、实验评估指标、章节组织结构等维度。
建议结合人工审阅进行最终判断。
"""

    def _save_review_report(self, review, output_path, input_path):
        if output_path is None:
            out_file = input_path.parent / f"review_{input_path.stem}.md"
        else:
            out_path = Path(output_path)
            # If output_path is a directory, put report file inside it
            if out_path.is_dir() or (not out_path.suffix):
                out_path.mkdir(parents=True, exist_ok=True)
                out_file = out_path / f"review_{input_path.stem}.md"
            else:
                out_file = out_path

        contrib_lines = chr(10).join(f"- {c}" for c in review.contributions) if review.contributions else "- (not extracted)"
        paper_lim_lines = chr(10).join(f"- {l}" for l in review.limitations_paper) if review.limitations_paper else "- (not mentioned in paper)"
        observed_lim_lines = chr(10).join(f"- {l}" for l in review.limitations_observed) if review.limitations_observed else "- (none identified)"
        ref_lines = chr(10).join(f"{i+1}. {r}" for i, r in enumerate(review.key_references)) if review.key_references else "- (not extracted)"
        future_lines = chr(10).join(f"- {d}" for d in review.future_directions) if review.future_directions else "- (not identified)"
        questions_lines = chr(10).join(f"{i+1}. {q}" for i, q in enumerate(review.critical_questions)) if review.critical_questions else "- (not identified)"

        report_header = f"""# Academic Paper Deep Reading Report

**Review Time**: {datetime.now():%Y-%m-%d %H:%M:%S}
**Review Standard**: IEEE
**Paper File**: {input_path.name}
**Title**: {review.title or "N/A"}
**Authors**: {review.authors or "N/A"}

---

## Reading Guide

{review.reading_guide or "(No reading guide provided)"}

---

## 1. Research Problem & Motivation

### 1.1 Problem

{review.research_problem or "(Not extracted)"}

### 1.2 Motivation

{review.research_motivation or "(Not extracted)"}

---

## 2. Methodology Deep Dive

### 2.1 Pipeline

{review.methodology_breakdown or "(Not extracted)"}

### 2.2 Mathematical Core

{review.mathematical_core or "(Not extracted)"}

---

## 3. Experiments & Evaluation

### 3.1 Setup

{review.experiment_setup or "(Not extracted)"}

### 3.2 Key Results

{review.key_results or "(Not extracted)"}

---

## 4. Contributions

{contrib_lines}

---

## 5. Score Overview

| Dimension | Score | Weight |
|-----------|-------|--------|
| Technical Depth | {review.technical_depth}/100 | 30% |
| Experimental Quality | {review.experimental_quality}/100 | 25% |
| Clarity | {review.clarity}/100 | 20% |
| Novelty | {review.novelty}/100 | 25% |
| **Overall** | **{review.overall_score}/100** | 100% |

> **Recommendation: {review.recommendation}**

---

## 6. Strengths

{chr(10).join("-" + s for s in review.strengths) if review.strengths else "- (Not listed)"}

## 7. Weaknesses

{chr(10).join("-" + w for w in review.weaknesses) if review.weaknesses else "- (Not listed)"}

---

## 8. Limitations

### 8.1 Acknowledged by Authors

{paper_lim_lines}

### 8.2 Observed by Reviewer

{observed_lim_lines}

---

## 9. Critical Questions

{questions_lines}

---

## 10. Reproducibility

{review.reproducibility_assessment or "(Not assessed)"}

---

## 11. Practical Value

{review.practical_value or "(Not assessed)"}

---

## 12. Future Directions

{future_lines}

---

## 13. Key References

{ref_lines}

---

## 14. Detailed Comments

{review.detailed_comments or "(No detailed comments)"}

---

*Report generated by DeerFlow Academic Paper Review Skill (v{self.version})*
*Powered by Deep Reading Question Framework - 14 dimensions of analysis*
"""

        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(report_header, encoding="utf-8")
        console.print(f"\n  Deep Reading Report saved to: {out_file}")
        return str(out_file)
