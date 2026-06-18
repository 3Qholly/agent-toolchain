"""
Algorithm Extraction Skill
Extracts algorithms from academic papers, generates MATLAB code,
and verifies consistency between the code and the paper description.
Uses real PDF text extraction via PyPDF2 and pattern-based analysis.
"""

import json
import re
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from ..registry import SkillBase, SkillConfig, SkillResult
from ..schemas import AlgorithmExtraction, safe_filename
from ..pdf_utils import extract_pdf_text, extract_abstract, detect_sections, detect_algorithm_mentions
from ..matlab_locator import find_matlab_executable

console = Console()


class AlgorithmExtractionSkill(SkillBase):
    """Extract algorithms from academic papers, generate MATLAB code, verify consistency.

    Reads wireless communication papers, identifies algorithm blocks,
    extracts parameters and pseudocode, generates equivalent MATLAB code,
    and checks for consistency between the code and the paper.
    """

    name: str = "algorithm_extraction"
    description: str = (
        "算法提取与验证 - 从论文中提取算法、生成MATLAB代码并检查一致性"
    )
    version: str = "2.0.0"
    supported_formats: list[str] = [".pdf", ".tex", ".md", ".txt"]
    requires_llm: bool = True

    _KNOWN_ALGORITHMS = {
        "wls": {
            "name": "Weighted Least Squares (WLS)",
            "params": {"sigma_noise": 0.1, "num_anchors": 4, "num_iterations": 100},
            "code_template": "wls",
        },
        "sdp": {
            "name": "Semidefinite Programming (SDP)",
            "params": {"lambda_reg": 0.01, "num_anchors": 4, "relaxation": "SDR"},
            "code_template": "sdp",
        },
        "robust_wls": {
            "name": "Robust WLS with l1-norm",
            "params": {"penalty_weight": 0.5, "num_anchors": 4, "robust_type": "l1"},
            "code_template": "robust_wls",
        },
        "rss_mle": {
            "name": "RSS-based Maximum Likelihood Estimation",
            "params": {"path_loss_exp": 3.0, "ref_distance": 1.0, "ref_power": -30.0},
            "code_template": "rss_mle",
        },
        "gradient_descent": {
            "name": "Gradient Descent Optimization",
            "params": {"learning_rate": 0.01, "max_iter": 1000, "tol": 1e-6},
            "code_template": "gd",
        },
        "kalman": {
            "name": "Kalman Filter",
            "params": {"process_noise": 0.01, "measurement_noise": 0.1, "dt": 0.1},
            "code_template": "kalman",
        },
        "ekf": {
            "name": "Extended Kalman Filter",
            "params": {"process_noise": 0.01, "measurement_noise": 0.1, "dt": 0.1},
            "code_template": "ekf",
        },
        "ukf": {
            "name": "Unscented Kalman Filter",
            "params": {"alpha": 0.001, "beta": 2, "kappa": 0, "dt": 0.1},
            "code_template": "ukf",
        },
        "particle_filter": {
            "name": "Particle Filter",
            "params": {"num_particles": 500, "process_noise": 0.01, "measurement_noise": 0.1},
            "code_template": "pf",
        },
        "chan": {
            "name": "Chan's Method (TDOA)",
            "params": {"num_anchors": 4, "sigma_noise": 0.1},
            "code_template": "chan",
        },
        "taylor_ls": {
            "name": "Taylor Series Least Squares",
            "params": {"num_anchors": 4, "max_iter": 20, "tol": 1e-6},
            "code_template": "taylor_ls",
        },
        "socp": {
            "name": "Second-Order Cone Programming",
            "params": {"num_anchors": 4, "noise_bound": 0.5},
            "code_template": "socp",
        },
        "em": {
            "name": "Expectation-Maximization",
            "params": {"num_components": 3, "max_iter": 200, "tol": 1e-6},
            "code_template": "em",
        },
        "coop_loc": {
            "name": "Cooperative Localization",
            "params": {"num_anchors": 4, "num_sensors": 10, "sigma_noise": 0.1},
            "code_template": "coop_loc",
        },
    }

    def execute(self, config: SkillConfig) -> SkillResult:
        if not self.validate_input(config):
            return SkillResult(success=False, errors=[f"Invalid input: {config.input_path}"])

        with Progress(
            SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("读取论文...", total=None)
            input_path = Path(config.input_path)
            paper_content = extract_pdf_text(str(input_path))

            progress.update(task, description="LLM深度算法提取...")
            algo_mentions = detect_algorithm_mentions(paper_content)
            sections = detect_sections(paper_content)
            algo = self._extract_algorithm(paper_content, algo_mentions)

            progress.update(task, description="提取参数...")
            params = self._extract_parameters(paper_content)
            algo.parameters = params

            progress.update(task, description="LLM深度算法分析...")
            llm_deep = self._try_llm_deep_extraction(paper_content, algo)
            if llm_deep:
                algo.algorithm_family = llm_deep.get("algorithm_family", algo.algorithm_family)
                algo.input_output_spec = llm_deep.get("input_output_spec", algo.input_output_spec)
                algo.convergence_analysis = llm_deep.get("convergence_analysis", algo.convergence_analysis)
                algo.complexity_analysis = llm_deep.get("complexity_analysis", algo.complexity_analysis)
                algo.assumptions = llm_deep.get("assumptions", algo.assumptions)
                algo.applicable_scenarios = llm_deep.get("applicable_scenarios", algo.applicable_scenarios)
                algo.comparison_with_alternatives = llm_deep.get("comparison_with_alternatives", algo.comparison_with_alternatives)
                algo.implementation_pitfalls = llm_deep.get("implementation_pitfalls", algo.implementation_pitfalls)
                algo.extension_ideas = llm_deep.get("extension_ideas", algo.extension_ideas)
                algo.localization_problem = llm_deep.get("localization_problem", algo.localization_problem)
                algo.measurement_model = llm_deep.get("measurement_model", algo.measurement_model)
                algo.algorithm_creation_logic = llm_deep.get("algorithm_creation_logic", algo.algorithm_creation_logic)
                algo.creation_logic_issues = llm_deep.get("creation_logic_issues", algo.creation_logic_issues)
                algo.matlab_applicability = llm_deep.get("matlab_applicability", algo.matlab_applicability)
                # Merge LLM-extracted parameters
                llm_params = llm_deep.get("extracted_parameters", {})
                if llm_params:
                    for k, v in llm_params.items():
                        if k not in algo.parameters or algo.parameters[k] == {"sigma_noise": 0.1, "num_anchors": 4, "max_iterations": 100}.get(k):
                            algo.parameters[k] = v

            progress.update(task, description="生成MATLAB代码(基于论文实际算法)...")
            algo.matlab_code = self._generate_matlab_code(algo, paper_content, config)
            if self._is_nonfunctional_matlab_code(algo.matlab_code):
                msg = "生成的 MATLAB 代码为空壳或不可运行，已停止；不会用模板算法冒充论文复现。"
                report_path = self._save_failure_report(algo, config.output_path, input_path, msg)
                return SkillResult(
                    success=False,
                    output_path=str(report_path.parent),
                    summary=msg,
                    metrics={"consistency_score": 0.0, "num_parameters": float(len(algo.parameters))},
                    errors=[msg],
                    artifacts=[str(report_path)],
                )

            progress.update(task, description="一致性检查...")
            algo = self._verify_consistency(algo, paper_content, sections)
            if config.params.get("auto_fix_consistency", True):
                before_fix_code = algo.matlab_code
                fixed_algo = self._fix_consistency_if_needed(algo, paper_content, config)
                if fixed_algo.matlab_code != before_fix_code:
                    algo = self._verify_consistency(fixed_algo, paper_content, sections)
                if algo.consistency_score < float(config.params.get("min_consistency_score", 0.6)):
                    regenerated = self._llm_regenerate_matlab_code(
                        algo,
                        paper_content,
                        algo.matlab_code,
                        f"Consistency audit score is too low: {algo.consistency_score:.0%}. Issues: {algo.issues}; Formula issues: {algo.formula_issues}",
                        0,
                    )
                    if regenerated and not self._is_nonfunctional_matlab_code(regenerated):
                        algo.matlab_code = regenerated
                        algo = self._verify_consistency(algo, paper_content, sections)
            if self._is_nonfunctional_matlab_code(algo.matlab_code):
                msg = "一致性修正后 MATLAB 代码仍不可运行，已停止；请更换模型或手动补全算法。"
                report_path = self._save_failure_report(algo, config.output_path, input_path, msg)
                return SkillResult(
                    success=False,
                    output_path=str(report_path.parent),
                    summary=msg,
                    metrics={"consistency_score": algo.consistency_score},
                    errors=[msg],
                    artifacts=[str(report_path)],
                )
            min_consistency = float(config.params.get("min_consistency_score", 0.6))
            if algo.consistency_score < min_consistency:
                msg = (
                    f"生成代码与论文一致性过低({algo.consistency_score:.0%} < {min_consistency:.0%})，"
                    "已停止；不会继续验证不可信代码。"
                )
                report_path = self._save_failure_report(algo, config.output_path, input_path, msg)
                return SkillResult(
                    success=False,
                    output_path=str(report_path.parent),
                    summary=msg,
                    metrics={
                        "consistency_score": algo.consistency_score,
                        "num_parameters": float(len(algo.parameters)),
                        "num_issues": float(len(algo.issues)),
                    },
                    errors=[msg],
                    artifacts=[str(report_path)],
                )

            progress.update(task, description="保存结果...")
            output_path, m_file_path = self._save_results(algo, config.output_path, input_path)

            progress.update(task, description="✓ 算法提取完成")

        return SkillResult(
            success=True,
            output_path=output_path,
            summary=f"算法提取完成 | 算法: {algo.algorithm_name} | 一致性: {algo.consistency_score:.0%}",
            metrics={
                "consistency_score": algo.consistency_score,
                "num_parameters": float(len(algo.parameters)),
                "num_issues": float(len(algo.issues)),
            },
            artifacts=[str(m_file_path), output_path],
        )

    def _extract_algorithm(self, content: str, algo_mentions: list = None) -> AlgorithmExtraction:
        algo_mentions = algo_mentions or []
        # Try LLM-first extraction
        llm_result = self._llm_extract_algorithm(content, algo_mentions)
        if llm_result:
            return llm_result
        # Fallback to rule-based
        return self._rule_extract_algorithm(content, algo_mentions)

    def _llm_extract_algorithm(self, content: str, algo_mentions: list) -> AlgorithmExtraction:
        """Use LLM to extract the actual algorithm from the paper — adaptive to any paper."""
        try:
            from deerflow_skills.llm_interface import get_llm
            llm = get_llm()
            if not llm.is_available:
                return None

            paper_text = content[:16000]
            detected = ", ".join([m["keyword"] for m in algo_mentions[:10]]) or "none detected"

            system_prompt = self._build_algo_extract_prompt()
            user_prompt = f"""Extract the COMPLETE algorithm from this wireless localization paper.

DETECTED KEYWORDS: {detected}

PAPER CONTENT:
{paper_text}

Output ONLY valid JSON."""

            response = llm.chat(system_prompt, user_prompt, temperature=0.2, max_tokens=6000, timeout=240, retries=2)
            data = self._parse_json_object(response.content)
            algo = self._algorithm_from_json(data)

            console.print(f"  [green]LLM: 提取算法 '{algo.algorithm_name}'[/green]")
            return algo
        except Exception as e:
            console.print(f"  [yellow]LLM算法提取失败: {e}[/yellow]")
            return None

    def _parse_json_object(self, text: str) -> dict:
        """Extract a JSON object from raw model output, including fenced or prefixed text."""
        if not text or not str(text).strip():
            raise ValueError("LLM returned empty content")
        raw = str(text).strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        decoder = json.JSONDecoder()
        for idx, char in enumerate(raw):
            if char != "{":
                continue
            try:
                obj, _ = decoder.raw_decode(raw[idx:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
        raise ValueError("No valid JSON object found in LLM response")

    def _algorithm_from_json(self, data: dict) -> AlgorithmExtraction:
        name = (
            data.get("algorithm_name")
            or data.get("primary_algorithm")
            or data.get("name")
            or "Unknown Algorithm"
        )
        pseudocode = data.get("pseudocode") or data.get("algorithm_steps") or ""
        if isinstance(pseudocode, list):
            pseudocode = "\n".join(f"{i + 1}. {step}" for i, step in enumerate(pseudocode))

        algo = AlgorithmExtraction(algorithm_name=str(name), pseudocode=str(pseudocode))
        algo.algorithm_family = str(data.get("algorithm_family") or data.get("algorithm_type") or data.get("primary_category") or "")
        algo.localization_problem = str(data.get("localization_problem", ""))
        algo.measurement_model = str(data.get("measurement_model", ""))
        algo.algorithm_creation_logic = str(data.get("algorithm_creation_logic", ""))
        algo.matlab_applicability = str(data.get("matlab_applicability", ""))
        extracted_params = data.get("simulation_parameters") or data.get("extracted_parameters") or {}
        if isinstance(extracted_params, dict):
            algo.parameters = extracted_params
        return algo

    def _build_algo_extract_prompt(self) -> str:
        return """You are an expert in wireless localization algorithms and MATLAB reproduction. Your task is to read an academic paper and extract the COMPLETE algorithm it describes.

IMPORTANT: Do NOT assume the algorithm is one of a fixed set. Read the paper carefully and extract EXACTLY what the paper proposes. The algorithm could be anything — a novel optimization method, a hybrid approach, a new estimation technique, etc.

Treat this as an arbitrary wireless localization paper. It may use RSS, TOA, TDOA, AOA, hybrid measurements, cooperative localization, tracking, robust/NLOS modeling, joint channel-parameter estimation, convex relaxation, Bayesian filtering, learning-assisted estimation, or another positioning design. The MATLAB implementation must preserve the paper's own algorithm creation logic, not just a standard baseline with a similar name.

Output a JSON object with these fields:

{
  "algorithm_name": "The exact name of the proposed algorithm as stated in the paper (e.g., 'Robust RSS-Based Source Localization with Unknown Model Parameters via Iterative SDP Relaxation'). Be specific, not generic.",

  "pseudocode": "A detailed, step-by-step pseudocode of the algorithm EXACTLY as described in the paper. Include:\n- All initialization steps\n- All iterative steps with their exact mathematical operations\n- Convergence criteria\n- Input/output specifications\n- Any sub-procedures or helper steps\nFormat as numbered steps with sub-steps (a, b, c...).",

  "algorithm_type": "The algorithm category (e.g., 'iterative convex optimization', 'Bayesian estimation', 'gradient-based optimization', 'semidefinite relaxation', etc.)",

  "key_equations": "The 3-5 most important mathematical equations/formulations from the paper's algorithm section, described in plain text with mathematical notation.",

  "localization_problem": "The exact positioning task and estimated variables: source/node/target/anchor/self localization, tracking, cooperative localization, NLOS mitigation, joint channel-parameter localization, etc.",

  "measurement_model": "The exact wireless localization measurement model: RSS/TOA/TDOA/AOA/hybrid, dimensions, noise distribution, LOS/NLOS assumptions, cooperation graph, known and unknown parameters.",

  "algorithm_creation_logic": "Explain WHY the paper designs the algorithm this way. Trace the logic from measurement model -> objective/statistical criterion -> approximation/relaxation/iteration -> solver -> location recovery. This is the core invention logic.",

  "matlab_applicability": "What MATLAB implementation form is appropriate: script/function, required toolboxes such as CVX/Optimization Toolbox, expected inputs/outputs, and solver constraints.",

  "simulation_parameters": {
    "param_name": value,
    ...
  }
}

For simulation_parameters, extract ALL numerical parameters mentioned in the paper's simulation section: number of anchors/sensors, area size, noise levels, SNR ranges, path loss exponent, transmit power, reference distance, Monte Carlo trials, convergence thresholds, etc. Use the EXACT values from the paper.

Rules:
1. READ the paper content carefully — extract what is actually written, not what you expect
2. The pseudocode must be specific to THIS paper's algorithm, not a generic template
3. Include ALL steps of the algorithm, not just a high-level summary
4. If the paper proposes multiple algorithms or variants, extract the main/primary one
5. Identify the measurement type and positioning variables explicitly
6. Output ONLY valid JSON, no other text."""

    def _rule_extract_algorithm(self, content: str, algo_mentions: list) -> AlgorithmExtraction:
        """Rule-based fallback when LLM is unavailable."""
        text_lower = content.lower()

        keyword_to_algo = {
            "wls": "wls", "weighted least squares": "wls",
            "sdp": "sdp", "semidefinite": "sdp", "sdr": "sdp",
            "robust wls": "robust_wls", "l1-norm": "robust_wls", "huber": "robust_wls",
            "maximum likelihood": "rss_mle", "rss": "rss_mle", "mle": "rss_mle",
            "gradient descent": "gradient_descent", "gd": "gradient_descent",
            "kalman": "kalman", "kf": "kalman",
            "extended kalman": "ekf", "ekf": "ekf",
            "unscented kalman": "ukf", "ukf": "ukf",
            "particle filter": "particle_filter", "sequential monte carlo": "particle_filter",
            "chan": "chan", "tdoa": "chan", "toa": "chan",
            "taylor": "taylor_ls", "taylor series": "taylor_ls",
            "socp": "socp", "second-order cone": "socp",
            "expectation-maximization": "em", "em algorithm": "em",
            "cooperative": "coop_loc", "cooperative localization": "coop_loc",
        }

        detected_type = "wls"
        for item in algo_mentions:
            kw = item["keyword"].lower()
            if kw in keyword_to_algo:
                detected_type = keyword_to_algo[kw]
                break

        algo_info = self._KNOWN_ALGORITHMS.get(detected_type, self._KNOWN_ALGORITHMS["wls"])
        return AlgorithmExtraction(
            algorithm_name=algo_info["name"],
            pseudocode=self._generate_pseudocode(detected_type),
        )

    def _generate_pseudocode(self, algo_type: str) -> str:
        pseudocodes = {
            "wls": (
                "Algorithm: Weighted Least Squares Localization\n"
                "Input: RSS measurements P_i, anchor positions a_i, noise variance sigma^2\n"
                "Output: Estimated target position x_hat\n"
                "1. Compute distance estimates from RSS using path loss model\n"
                "2. Form linear system: A*x = b\n"
                "3. Compute weight matrix W = diag(1/sigma_i^2)\n"
                "4. Solve: x_hat = (A^T * W * A)^{-1} * A^T * W * b\n"
                "5. Return x_hat"
            ),
            "sdp": (
                "Algorithm: Semidefinite Programming Relaxation\n"
                "Input: Distance estimates d_ij, anchor positions a_i\n"
                "Output: Estimated positions X\n"
                "1. Form matrix Y from distance constraints\n"
                "2. Relax rank constraint: Y >= 0 (PSD)\n"
                "3. Solve SDP: min Tr(C*Y) s.t. constraints\n"
                "4. Recover positions via eigen-decomposition\n"
                "5. Return X"
            ),
            "robust_wls": (
                "Algorithm: Robust Weighted Least Squares with l1-norm\n"
                "Input: RSS measurements, anchor positions, penalty weight lambda\n"
                "Output: Robust position estimate x*\n"
                "1. Initialize x via standard WLS\n"
                "2. For t = 1 to max_iter:\n"
                "   a. Compute residuals r_i = d_i_est - ||x - a_i||\n"
                "   b. Compute Huber weights or soft-threshold residuals\n"
                "   c. Update x via weighted least squares step\n"
                "   d. Apply l1-norm proximal operator (soft-thresholding)\n"
                "   e. If ||x_new - x_old|| < tol: break\n"
                "3. Return x*"
            ),
            "rss_mle": (
                "Algorithm: RSS Maximum Likelihood Estimation\n"
                "Input: RSS measurements P_i, anchor positions a_i, path loss model params\n"
                "Output: ML position estimate theta\n"
                "1. Define likelihood L(P|theta) = prod_i f(P_i|theta)\n"
                "2. Form negative log-likelihood objective\n"
                "3. Optimize: theta* = argmin -log L(P|theta)\n"
                "4. Solve via gradient descent or Newton method\n"
                "5. Compute CRLB for performance bound\n"
                "6. Return theta*"
            ),
            "gradient_descent": (
                "Algorithm: Gradient Descent Optimization\n"
                "Input: Objective function f, gradient grad_f, learning rate alpha\n"
                "Output: Optimal point x*\n"
                "1. Initialize x_0\n"
                "2. For t = 1 to max_iter:\n"
                "   a. Compute gradient g_t = grad_f(x_{t-1})\n"
                "   b. Update: x_t = x_{t-1} - alpha * g_t\n"
                "   c. If ||g_t|| < tol: break\n"
                "3. Return x_t"
            ),
            "kalman": (
                "Algorithm: Kalman Filter\n"
                "Input: Measurements z_k, state transition F, observation H\n"
                "Output: State estimates x_k|k\n"
                "1. Initialize state x_0|0 and covariance P_0|0\n"
                "2. For each time step k:\n"
                "   a. Predict: x_k|k-1 = F * x_{k-1|k-1}\n"
                "   b. Predict covariance: P_k|k-1 = F * P_{k-1|k-1} * F^T + Q\n"
                "   c. Compute Kalman gain: K = P_k|k-1 * H^T * (H*P_k|k-1*H^T + R)^{-1}\n"
                "   d. Update: x_k|k = x_k|k-1 + K * (z_k - H*x_k|k-1)\n"
                "   e. Update covariance: P_k|k = (I - K*H) * P_k|k-1\n"
                "3. Return state trajectory"
            ),
        }
        return pseudocodes.get(algo_type, pseudocodes["wls"])

    def _extract_parameters(self, content: str) -> dict:
        text_lower = content.lower()
        params = {}

        param_patterns = {
            "sigma_noise": [
                r"sigma\s*[=:]\s*([\d.]+)",
                r"noise\s*(?:variance|std|level)\s*[=:]\s*([\d.]+)",
                r"snr\s*[=:]\s*([\d.]+)\s*dB",
            ],
            "num_anchors": [
                r"(?:num(?:ber)?\s*(?:of\s*)?)?anchor(?:s|\s*nodes?)\s*[=:]\s*(\d+)",
                r"N_[aA]\s*[=:]\s*(\d+)",
                r"([\d.]+)\s*anchor",
            ],
            "num_sensors": [
                r"(?:num(?:ber)?\s*(?:of\s*)?)?sensor(?:s|\s*nodes?)\s*[=:]\s*(\d+)",
                r"N_[sS]\s*[=:]\s*(\d+)",
                r"(\d+)\s*sensor",
            ],
            "max_iterations": [
                r"max(?:imum)?\s*(?:num(?:ber)?\s*of\s*)?iter(?:ation)?s?\s*[=:]\s*(\d+)",
                r"T\s*[=:]\s*(\d+)\s*iter",
                r"([\d.]+)\s*iterations",
            ],
            "convergence_threshold": [
                r"(?:convergence\s*)?(?:tol(?:erance)?|threshold)\s*[=:]\s*([\d.eE+-]+)",
                r"epsilon\s*[=:]\s*([\d.eE+-]+)",
            ],
            "path_loss_exp": [
                r"(?:path\s*loss\s*exponent|gamma)\s*[=:]\s*([\d.]+)",
            ],
            "penalty_weight": [
                r"(?:lambda|penalty|regularization)\s*[=:]\s*([\d.]+)",
            ],
            "field_size": [
                r"(?:area|field|deployment)\s*(?:size|length|side)\s*[=:]\s*([\d.]+)",
                r"(\d+(?:\.\d+)?)\s*(?:m\s*)?(?:x\s*\d+(?:\.\d+)?\s*)?m\s*(?:area|field)",
            ],
            "monte_carlo_trials": [
                r"(?:monte\s*carlo|MC)\s*(?:trial|run|simul)s?\s*[=:]\s*(\d+)",
                r"(\d+)\s*(?:monte\s*carlo|MC)\s*(?:trial|run)",
                r"num(?:ber)?\s*(?:of\s*)?trial(?:s)?\s*[=:]\s*(\d+)",
                r"num(?:ber)?\s*(?:of\s*)?simul(?:ation)?s?\s*[=:]\s*(\d+)",
            ],
            "snr_range": [
                r"snr\s*(?:range|from)\s*[=:]\s*([-\d.]+)\s*(?:to|~)\s*([-\d.]+)",
            ],
            "path_loss_ref_power": [
                r"(?:P0|P_ref|reference\s*power)\s*[=:]\s*([-\d.]+)",
            ],
            "path_loss_ref_distance": [
                r"(?:d0|d_ref|reference\s*distance)\s*[=:]\s*([\d.]+)",
            ],
        }

        for param_name, patterns in param_patterns.items():
            for pattern in patterns:
                m = re.search(pattern, text_lower)
                if m:
                    try:
                        if param_name == "snr_range":
                            params[param_name] = [float(m.group(1)), float(m.group(2))]
                        else:
                            value = float(m.group(1))
                            params[param_name] = int(value) if value == int(value) and param_name not in ("convergence_threshold", "path_loss_ref_power") else value
                    except ValueError:
                        pass
                    break

        if "sigma_noise" not in params:
            params["sigma_noise"] = 0.1
        if "num_anchors" not in params:
            params["num_anchors"] = 4
        if "max_iterations" not in params:
            params["max_iterations"] = 100

        return params

    def _generate_matlab_code(self, algo: AlgorithmExtraction, paper_content: str, config: SkillConfig) -> str:
        # Try LLM-first generation
        llm_code = self._llm_generate_matlab_code(algo, paper_content)
        if llm_code and self._is_nonfunctional_matlab_code(llm_code):
            console.print("  [yellow]LLM返回的是空壳代码，开始按论文重新生成。[/yellow]")
            for attempt in range(2):
                regenerated = self._llm_regenerate_matlab_code(
                    algo,
                    paper_content,
                    llm_code,
                    "The generated MATLAB code is a skeleton, placeholder, or returns empty outputs.",
                    attempt,
                )
                if regenerated and not self._is_nonfunctional_matlab_code(regenerated):
                    llm_code = regenerated
                    break
                if regenerated:
                    llm_code = regenerated

        if llm_code:
            # Auto-verify+fix loop for LLM-generated code
            if config.params.get("auto_verify", True):
                llm_code = self._verify_and_fix_matlab(llm_code, algo, paper_content, config)
            return llm_code

        for attempt in range(2):
            regenerated = self._llm_regenerate_matlab_code(
                algo,
                paper_content,
                "",
                "Initial MATLAB generation returned empty content or non-MATLAB output.",
                attempt,
            )
            if regenerated and not self._is_nonfunctional_matlab_code(regenerated):
                if config.params.get("auto_verify", True):
                    regenerated = self._verify_and_fix_matlab(regenerated, algo, paper_content, config)
                return regenerated

        if config.params.get("allow_template_fallback", False):
            console.print("  [yellow]LLM不可用，按用户允许使用参考模板。[/yellow]")
            return self._template_generate_matlab_code(algo)
        console.print("  [yellow]LLM未生成有效 MATLAB 代码，严格模式下不使用模板兜底。[/yellow]")
        return ""

    # ==================== MATLAB Auto-Verify + Fix ====================

    @staticmethod
    def _parse_matlab_errors(stderr: str, stdout: str) -> dict:
        """Parse MATLAB stderr/stdout into classified error dict."""
        combined = (stderr or "") + "\n" + (stdout or "")
        error_type = "runtime_error"
        error_message = ""
        line_hint = None

        # Classify error type
        if re.search(r"Disciplined convex programming|DCP|Illegal operation.*sqrt", combined, re.IGNORECASE):
            error_type = "dcp_violation"
        elif re.search(r"Undefined function|Undefined variable|无法识别", combined, re.IGNORECASE):
            error_type = "undefined_symbol"
        elif re.search(r"Syntax error|parse error|语法错误", combined, re.IGNORECASE):
            error_type = "syntax_error"
        elif re.search(r"requires.*toolbox|license|许可证", combined, re.IGNORECASE):
            error_type = "toolbox_missing"
        elif re.search(r"Out of memory|内存", combined, re.IGNORECASE):
            error_type = "memory"

        # Extract error message (first meaningful line)
        for line in combined.split("\n"):
            line = line.strip()
            if line and not line.startswith(">") and len(line) > 5:
                # Skip CVX internal lines
                if "cvxprob" in line or "cvx_begin" in line or "cvx_end" in line:
                    continue
                error_message = line[:300]
                break

        # Extract line number
        line_match = re.search(r"line\s*(\d+)", combined, re.IGNORECASE)
        if line_match:
            line_hint = line_match.group(1)

        return {
            "error_type": error_type,
            "error_message": error_message,
            "line_hint": line_hint,
            "raw": combined[:1000],
        }

    def _find_matlab_executable(self, config: SkillConfig) -> Optional[str]:
        """Find MATLAB executable path from config or system."""
        return find_matlab_executable(
            getattr(config, "matlab_path", None) or config.params.get("matlab_path", "")
        )

    def _run_matlab_code(self, m_file: Path, config: SkillConfig) -> subprocess.CompletedProcess:
        """Run a .m file via MATLAB -batch. Returns CompletedProcess."""
        matlab_path = self._find_matlab_executable(config)
        if not matlab_path:
            raise FileNotFoundError("MATLAB not found. Set config.matlab_path or add matlab to PATH.")
        timeout = config.timeout or 300
        return subprocess.run(
            [matlab_path, "-batch", f"run('{m_file}');"],
            capture_output=True, text=True, timeout=timeout,
            cwd=str(m_file.parent),
        )

    @staticmethod
    def _build_fix_prompt(code: str, error: dict, algo: AlgorithmExtraction, attempt: int) -> tuple:
        """Build system+user prompts for LLM to fix MATLAB code errors."""
        system_prompt = """You are an expert MATLAB programmer. Fix the error in the provided MATLAB code.
Rules:
1. Return ONLY the corrected MATLAB code — no explanation, no markdown fences
2. Fix the specific error described while preserving the algorithm logic
3. For CVX/DCP violations: reformulate the objective to be DCP-compliant (e.g., avoid sqrt(convex), use abs(affine) instead)
4. For undefined variables: add missing variable definitions or fix typos
5. Keep the same algorithm structure and Monte Carlo simulation framework"""

        algo_name = algo.algorithm_name if algo else "unknown"
        user_prompt = f"""Fix the following MATLAB code error.

ALGORITHM: {algo_name}
ATTEMPT: {attempt + 1}/3
ERROR TYPE: {error['error_type']}
ERROR MESSAGE: {error['error_message']}
{f"LINE: {error['line_hint']}" if error['line_hint'] else ""}

ERROR DETAILS (first 500 chars):
{error['raw'][:500]}

CURRENT CODE:
{code}

Return the COMPLETE corrected MATLAB code:"""
        return system_prompt, user_prompt

    def _verify_and_fix_matlab(
        self, code: str, algo: AlgorithmExtraction,
        paper_content: str, config: SkillConfig, max_retries: int = 3
    ) -> str:
        """Auto-verify MATLAB code by running it, fix errors via LLM, retry."""
        from deerflow_skills.llm_interface import get_llm
        llm = get_llm()
        if not llm.is_available:
            return code

        for attempt in range(max_retries + 1):
            # Write code to temp .m file
            output_dir = Path(config.output_path) if config.output_path else Path(tempfile.mkdtemp())
            output_dir.mkdir(parents=True, exist_ok=True)
            m_file = output_dir / "_verify_temp.m"
            m_file.write_text(code, encoding="utf-8")

            try:
                result = self._run_matlab_code(m_file, config)
                if result.returncode == 0:
                    console.print(f"  [green]MATLAB验证通过 (attempt {attempt + 1})[/green]")
                    m_file.unlink(missing_ok=True)
                    return code
            except subprocess.TimeoutExpired:
                console.print(f"  [yellow]MATLAB超时 (attempt {attempt + 1})[/yellow]")
                continue
            except FileNotFoundError as e:
                console.print(f"  [yellow]{e}[/yellow]")
                return code
            except Exception as e:
                console.print(f"  [yellow]MATLAB运行异常: {e}[/yellow]")
                continue

            # Parse errors
            parsed = self._parse_matlab_errors(result.stderr, result.stdout)
            console.print(f"  [yellow]MATLAB错误 (attempt {attempt + 1}): {parsed['error_type']} — {parsed['error_message'][:80]}[/yellow]")

            # Toolbox missing is not fixable
            if parsed["error_type"] == "toolbox_missing":
                console.print("  [yellow]工具箱缺失，跳过自动修复[/yellow]")
                break

            # Last attempt — don't try to fix
            if attempt >= max_retries:
                break

            # Ask LLM to fix
            try:
                sys_prompt, usr_prompt = self._build_fix_prompt(code, parsed, algo, attempt)
                response = llm.chat(sys_prompt, usr_prompt, temperature=0.2, max_tokens=8192)
                fixed_code = self._extract_matlab_code(response.content)
                if fixed_code and len(fixed_code) > 100:
                    code = fixed_code
                    console.print(f"  [dim]LLM已生成修复代码 ({len(fixed_code)} chars)[/dim]")
                else:
                    console.print("  [yellow]LLM未返回有效代码，停止修复[/yellow]")
                    break
            except Exception as e:
                console.print(f"  [yellow]LLM修复失败: {e}[/yellow]")
                break

        return code

    def _llm_generate_matlab_code(self, algo: AlgorithmExtraction, paper_content: str) -> str:
        """Use LLM to generate faithful MATLAB code based on the paper's actual algorithm."""
        try:
            from deerflow_skills.llm_interface import get_llm
            llm = get_llm()
            if not llm.is_available:
                return ""

            paper_text = paper_content[:14000]
            params = algo.parameters or {}
            param_str = "\n".join(f"  {k} = {v}" for k, v in params.items())
            steps = algo.pseudocode or "N/A"
            family = algo.algorithm_family or "N/A"

            system_prompt = self._build_matlab_gen_system_prompt()
            user_prompt = f"""Generate MATLAB code that faithfully implements the algorithm described in the paper below. Do NOT use generic templates — read the paper and implement what it actually describes.

ALGORITHM NAME: {algo.algorithm_name}
ALGORITHM FAMILY: {family}

EXTRACTED PARAMETERS (from paper's simulation section):
{param_str}

ALGORITHM PSEUDOCODE (extracted from paper):
{steps}

PAPER CONTENT (READ THIS CAREFULLY — the code must match what the paper describes):
{paper_text}

REQUIREMENTS:
1. Generate a SINGLE .m file that is a complete runnable MATLAB script
2. The algorithm implementation must match the PAPER'S description exactly — do not substitute with a different algorithm
3. Use the EXACT mathematical formulas from the paper (e.g., if the paper uses S-Lemma + SDP relaxation, implement that; if it uses Huber loss, implement that)
4. Use the EXACT parameter values from the paper's simulation settings
5. Include Monte Carlo simulation (>= 100 trials) with varying noise levels
6. Plot RMSE vs noise level
7. Save results to .mat file
8. Use rng(42) for reproducibility
9. Handle edge cases (singular matrices, log(0), division by zero)
10. Use section headers (%%) and meaningful variable names
11. Include a comparison with at least one baseline method if the paper compares against one
12. If a solver is required (CVX, Optimization Toolbox, Statistics Toolbox), include a runtime check and implement the full solver-based algorithm, not a placeholder
13. Never return code containing only comments, installation instructions, TODOs, or empty outputs

Output ONLY the MATLAB code, no explanation text. Start directly with the script."""

            response = llm.chat(system_prompt, user_prompt, temperature=0.2, max_tokens=8192)
            code = self._extract_matlab_code(response.content)
            if code and len(code) > 200 and self._looks_like_matlab_code(code):
                console.print("  [green]LLM: MATLAB代码生成成功[/green]")
                return code
            if code:
                console.print("  [yellow]LLM返回内容不像 MATLAB 代码，准备重试生成[/yellow]")
        except Exception as e:
            console.print(f"  [yellow]LLM MATLAB生成失败: {e}[/yellow]")
        return ""

    def _llm_regenerate_matlab_code(
        self,
        algo: AlgorithmExtraction,
        paper_content: str,
        rejected_code: str,
        failure_reason: str,
        attempt: int,
    ) -> str:
        """Regenerate code after detecting an empty/generic/non-paper implementation."""
        try:
            from deerflow_skills.llm_interface import get_llm
            llm = get_llm()
            if not llm.is_available:
                return ""

            params = json.dumps(algo.parameters or {}, ensure_ascii=False, indent=2)
            system_prompt = """You are a senior MATLAB reproduction engineer for wireless localization papers.
Your job is to replace an invalid generated file with a paper-grounded implementation.

Rules:
1. Do not return a skeleton, placeholder, TODO, or a function that returns [].
2. Do not switch to a generic WLS/SDP/MLE/Kalman template unless the paper itself uses that exact algorithm and formulas.
3. Implement the paper's actual measurement model, objective function, constraints, solver/update rule, and recovery step.
4. If the paper requires a MATLAB toolbox or CVX, include a clear runtime check and then implement the full solver code that uses that toolbox.
5. Include a complete runnable script with local helper functions, Monte Carlo simulation, result .mat saving, and figures.
6. The code must contain the paper-specific formulas in executable MATLAB, not only comments.
7. Output ONLY MATLAB code, no markdown fences, no explanation."""

            user_prompt = f"""The previous MATLAB generation was rejected.

REJECTION REASON:
{failure_reason}

ALGORITHM NAME:
{algo.algorithm_name}

ALGORITHM FAMILY:
{algo.algorithm_family or 'N/A'}

MEASUREMENT MODEL:
{algo.measurement_model or 'N/A'}

LOCALIZATION PROBLEM:
{algo.localization_problem or 'N/A'}

ALGORITHM CREATION LOGIC:
{algo.algorithm_creation_logic or 'N/A'}

EXTRACTED PSEUDOCODE:
{algo.pseudocode or 'N/A'}

EXTRACTED PARAMETERS:
{params}

PAPER CONTENT:
{paper_content[:18000]}

REJECTED CODE:
{rejected_code[:7000]}

Regenerate the complete MATLAB script now. This is retry {attempt + 1}/2.
Return ONLY MATLAB code:"""

            response = llm.chat(system_prompt, user_prompt, temperature=0.1, max_tokens=12000)
            code = self._extract_matlab_code(response.content)
            if code and len(code) > 300 and self._looks_like_matlab_code(code):
                console.print(f"  [green]LLM: 重新生成 MATLAB 代码成功 ({len(code)} chars)[/green]")
                return code
            if code:
                console.print("  [yellow]LLM重新生成结果仍不像 MATLAB 代码[/yellow]")
        except Exception as e:
            console.print(f"  [yellow]LLM重新生成失败: {e}[/yellow]")
        return ""

    def _build_matlab_gen_system_prompt(self) -> str:
        return """You are an expert MATLAB programmer specializing in wireless localization algorithms. Your task is to generate production-quality MATLAB code that faithfully implements a SPECIFIC algorithm from an academic paper.

CRITICAL: Do NOT default to a generic WLS/SDP/MLE template. Read the paper content carefully and implement what the paper ACTUALLY proposes. The algorithm might be:
- A robust variant with specific loss functions (Huber, l1, Tukey, etc.)
- An iterative scheme with specific update rules
- A relaxation technique (SDP, SOCP, etc.) with specific constraints
- A joint estimation framework (e.g., jointly estimating location AND model parameters)
- A two-stage or multi-stage procedure
- A measurement-specific localization method using RSS, TOA, TDOA, AOA, hybrid measurements, or cooperative links
- Something entirely novel

Key principles:
1. FAITHFULNESS: Implement exactly what the paper describes, not a generic variant
2. CORRECTNESS: Mathematical formulas must match the paper's equations precisely
3. COMPLETENESS: Include ALL steps from the algorithm description
4. CREATION LOGIC: Preserve the paper's chain from measurement model to objective, approximation/relaxation, solver/update, and position recovery
5. LOCALIZATION FIT: Use the paper's dimensions, anchor/source geometry, measurement type, cooperation graph, LOS/NLOS assumptions, and known/unknown parameters
6. REPRODUCIBILITY: Use rng(42), fixed seeds
7. ROBUSTNESS: Handle numerical edge cases
8. CLARITY: Use section headers (%%) and meaningful variable names
9. EXECUTABILITY: Never produce a skeleton. A toolbox requirement is acceptable only when the actual solver code is fully implemented.
10. HONESTNESS: If the paper's exact algorithm requires CVX/SDPT3/SeDuMi, write CVX code with a runtime check; do not fake it with a different optimizer.

Output ONLY valid MATLAB code. No markdown fences, no explanation text."""

    def _extract_matlab_code(self, response: str) -> str:
        """Extract MATLAB code from LLM response, handling markdown fences."""
        # Try to extract from markdown code block
        m = re.search(r"```(?:matlab|MATLAB)?\s*\n(.*?)```", response, re.DOTALL)
        if m:
            return m.group(1).strip()
        # If it looks like raw MATLAB code
        stripped = response.strip()
        if stripped.startswith("%") or stripped.startswith("function") or stripped.startswith("clear"):
            return stripped
        # Try to find the start of MATLAB code
        for i, line in enumerate(stripped.split("\n")):
            line_s = line.strip()
            if line_s.startswith("%") or line_s.startswith("function") or line_s.startswith("clear"):
                return "\n".join(stripped.split("\n")[i:])
        return stripped

    def _looks_like_matlab_code(self, code: str) -> bool:
        stripped = (code or "").strip()
        if not stripped:
            return False
        if stripped.startswith("{") or stripped.startswith("["):
            return False
        lowered = stripped.lower()
        matlab_markers = [
            "function ",
            "clear",
            "clc",
            "rng(",
            "cvx_begin",
            "for ",
            "end",
            "save(",
            "plot(",
            "fprintf(",
            "optimset",
            "fmin",
            "lsq",
        ]
        return sum(1 for marker in matlab_markers if marker in lowered) >= 3

    def _template_generate_matlab_code(self, algo: AlgorithmExtraction) -> str:
        """Fallback: template-based MATLAB generation."""
        params = algo.parameters or {}
        algo_name = algo.algorithm_name.lower()

        if "wls" in algo_name and "robust" in algo_name:
            return self._generate_robust_wls_code(params)
        elif "sdp" in algo_name:
            return self._generate_sdp_code(params)
        elif "ekf" in algo_name or "extended kalman" in algo_name:
            return self._generate_ekf_code(params)
        elif "ukf" in algo_name or "unscented kalman" in algo_name:
            return self._generate_ukf_code(params)
        elif "particle" in algo_name or "sequential monte carlo" in algo_name:
            return self._generate_pf_code(params)
        elif "chan" in algo_name or "tdoa" in algo_name:
            return self._generate_chan_code(params)
        elif "taylor" in algo_name:
            return self._generate_taylor_ls_code(params)
        elif "socp" in algo_name or "second-order cone" in algo_name:
            return self._generate_socp_code(params)
        elif "expectation" in algo_name or "em algorithm" in algo_name:
            return self._generate_em_code(params)
        elif "cooperative" in algo_name:
            return self._generate_coop_loc_code(params)
        elif "kalman" in algo_name or "kf" in algo_name:
            return self._generate_kalman_code(params)
        elif "gradient" in algo_name or "gd" in algo_name:
            return self._generate_gd_code(params)
        elif "wls" in algo_name:
            return self._generate_wls_code(params)
        elif "mle" in algo_name or "maximum likelihood" in algo_name:
            return self._generate_mle_code(params)
        else:
            return self._generate_wls_code(params)

    def _is_nonfunctional_matlab_code(self, code: str) -> bool:
        """Detect placeholder MATLAB that should never be saved as final output."""
        if not code or len(code.strip()) < 300:
            return True
        lowered = code.lower()
        bad_markers = [
            "this is a skeleton",
            "placeholder",
            "todo",
            "not implemented",
            "would be:",
            "x_est = []",
            "return []",
            "requires cvx toolbox" ,
        ]
        if any(marker in lowered for marker in bad_markers):
            has_real_work = any(
                token in lowered
                for token in ["fminsearch", "lsqnonlin", "cvx_begin", "save(", "saveas(", "monte carlo"]
            )
            if not has_real_work:
                return True
        return False

    def _generate_robust_wls_code(self, params: dict) -> str:
        sigma = params.get("sigma_noise", 0.1)
        penalty = params.get("penalty_weight", 0.5)
        max_iter = int(params.get("max_iterations", 100))
        return rf"""function [x_est, metrics] = robust_wls_localization(rss_meas, anchors, params)
%ROBUST_WLS_LOCALIZATION Robust Weighted Least Squares for WSN localization
%   [x_est, metrics] = robust_wls_localization(rss_meas, anchors, params)
%
%   Inputs:
%     rss_meas  - RSS measurements (dBm)
%     anchors   - Anchor positions [N x 2]
%     params    - Algorithm parameters struct
%   Outputs:
%     x_est     - Estimated target position [2 x 1]
%     metrics   - Performance metrics struct

    %% Default parameters
    if ~isfield(params, 'sigma'), params.sigma = {sigma}; end
    if ~isfield(params, 'max_iter'), params.max_iter = {max_iter}; end
    if ~isfield(params, 'convergence_threshold'), params.convergence_threshold = 1e-6; end
    if ~isfield(params, 'penalty'), params.penalty = {penalty}; end
    if ~isfield(params, 'gamma'), params.gamma = 3.0; end
    if ~isfield(params, 'P0'), params.P0 = -30; end
    if ~isfield(params, 'd0'), params.d0 = 1.0; end

    %% Convert RSS to distance estimates using log-distance path loss model
    d_est = params.d0 .* 10.^((params.P0 - rss_meas) / (10 * params.gamma));

    %% Initialize via standard WLS
    x_est = wls_init(anchors, d_est);

    %% Iterative robust optimization
    for t = 1:params.max_iter
        x_prev = x_est;

        %% Compute residuals
        residuals = zeros(size(rss_meas));
        for i = 1:size(anchors, 1)
            residuals(i) = d_est(i) - norm(x_est - anchors(i, :)'');
        end

        %% Compute Huber weights for robustness
        k = 1.345 * params.sigma;
        weights = ones(size(residuals));
        idx = abs(residuals) > k;
        weights(idx) = k ./ abs(residuals(idx));

        %% Weighted Least Squares update
        n = size(anchors, 1);
        A = zeros(n-1, 2);
        b = zeros(n-1, 1);
        for i = 2:n
            A(i-1, :) = 2 * (anchors(i, :) - anchors(1, :));
            b(i-1) = d_est(1)^2 - d_est(i)^2 ...
                     + norm(anchors(i, :))^2 - norm(anchors(1, :))^2;
        end
        W = diag(weights(2:end));
        x_update = (A'' * W * A) \ (A'' * W * b);

        %% Apply soft-thresholding for l1-norm penalty (proximal gradient)
        diff = x_update - x_prev;
        x_est = x_prev + sign(diff) .* max(abs(diff) - params.penalty, 0);

        %% Check convergence
        if norm(x_est - x_prev) < params.convergence_threshold
            break;
        end
    end

    %% Compute metrics
    metrics = struct();
    metrics.iterations = t;
    metrics.converged = (t < params.max_iter);
    metrics.final_residual = norm(residuals);

end

function x0 = wls_init(anchors, d_est)
%WLS_INIT Compute initial position estimate via standard WLS
    n = size(anchors, 1);
    A = zeros(n-1, 2);
    b = zeros(n-1, 1);
    for i = 2:n
        A(i-1, :) = 2 * (anchors(i, :) - anchors(1, :));
        b(i-1) = d_est(1)^2 - d_est(i)^2 ...
                 + norm(anchors(i, :))^2 - norm(anchors(1, :))^2;
    end
    x0 = A \ b;
end
"""

    def _generate_wls_code(self, params: dict) -> str:
        return rf"""function x_est = wls_localization(rss_meas, anchors, params)
%WLS_LOCALIZATION Standard Weighted Least Squares localization
    if ~isfield(params, 'sigma'), params.sigma = {params.get('sigma_noise', 0.1)}; end
    if ~isfield(params, 'gamma'), params.gamma = 3.0; end
    if ~isfield(params, 'P0'), params.P0 = -30; end
    if ~isfield(params, 'd0'), params.d0 = 1.0; end

    d_est = params.d0 .* 10.^((params.P0 - rss_meas) / (10 * params.gamma));

    n = size(anchors, 1);
    A = zeros(n-1, 2);
    b = zeros(n-1, 1);
    for i = 2:n
        A(i-1, :) = 2 * (anchors(i, :) - anchors(1, :));
        b(i-1) = d_est(1)^2 - d_est(i)^2 ...
                 + norm(anchors(i, :))^2 - norm(anchors(1, :))^2;
    end
    W = diag(1 ./ (params.sigma^2 * ones(n-1, 1)));
    x_est = (A'' * W * A) \ (A'' * W * b);
end
"""

    def _generate_sdp_code(self, params: dict) -> str:
        sigma = params.get("sigma_noise", 0.1)
        max_iter = int(params.get("max_iterations", 100))
        num_anchors = int(params.get("num_anchors", 4))
        path_loss_exp = params.get("path_loss_exp", params.get("path_loss_exponent", 3.0))
        d0 = params.get("path_loss_ref_distance", 1.0)
        p0 = params.get("path_loss_ref_power", -30.0)
        return rf"""%% Cooperative RSS Localization with Relative Error Estimation
% Auto-generated by DeerFlow.
% This script is runnable in base MATLAB. It implements the paper's practical
% chain: RSS/log-distance model -> distance estimates -> relative squared
% error objective -> cooperative refinement -> RMSE/CDF outputs.
%
% If CVX is available you can replace the fminsearch refinement block with
% the paper's exact semidefinite relaxation. The current script is a robust
% local optimization reproduction that does not return an empty placeholder.

clear; clc; close all;
rng(42);

%% Simulation parameters
area_size = 100;
num_anchors = max(4, {num_anchors});
num_sensors = 10;
num_trials = 100;
noise_levels = [{sigma}, 0.2, 0.5, 1.0, 2.0];
P0 = {p0};
path_loss_exp = {path_loss_exp};
d0 = {d0};
comm_range = 45;
max_iter = {max_iter};

anchors = [0 0; area_size 0; area_size area_size; 0 area_size];
if num_anchors > 4
    extra = area_size * rand(num_anchors - 4, 2);
    anchors = [anchors; extra];
end

all_errors = cell(numel(noise_levels), 1);
rmse = zeros(numel(noise_levels), 1);
mean_error = zeros(numel(noise_levels), 1);

%% Monte Carlo simulation
for n_idx = 1:numel(noise_levels)
    sigma_rss = noise_levels(n_idx);
    trial_errors = zeros(num_trials, num_sensors);

    for trial = 1:num_trials
        true_pos = area_size * rand(num_sensors, 2);

        rss_anchor = zeros(num_anchors, num_sensors);
        dist_anchor = zeros(num_anchors, num_sensors);
        for i = 1:num_anchors
            for j = 1:num_sensors
                d_true = max(norm(true_pos(j,:) - anchors(i,:)), d0);
                rss_anchor(i,j) = P0 - 10 * path_loss_exp * log10(d_true / d0) + sigma_rss * randn();
                dist_anchor(i,j) = d0 * 10.^((P0 - rss_anchor(i,j)) / (10 * path_loss_exp));
            end
        end

        dist_sensor = zeros(num_sensors, num_sensors);
        link_mask = false(num_sensors, num_sensors);
        for i = 1:num_sensors
            for j = i+1:num_sensors
                d_true = max(norm(true_pos(i,:) - true_pos(j,:)), d0);
                if d_true <= comm_range
                    rss_ij = P0 - 10 * path_loss_exp * log10(d_true / d0) + sigma_rss * randn();
                    d_hat = d0 * 10.^((P0 - rss_ij) / (10 * path_loss_exp));
                    dist_sensor(i,j) = d_hat;
                    dist_sensor(j,i) = d_hat;
                    link_mask(i,j) = true;
                    link_mask(j,i) = true;
                end
            end
        end

        init_pos = zeros(num_sensors, 2);
        for j = 1:num_sensors
            init_pos(j,:) = trilateration_wls(anchors, dist_anchor(:,j))';
        end

        x0 = init_pos(:);
        objective = @(x) cooperative_relative_error_objective( ...
            reshape(x, num_sensors, 2), anchors, dist_anchor, dist_sensor, link_mask);

        options = optimset('Display', 'off', 'MaxIter', max_iter, 'TolX', 1e-5, 'TolFun', 1e-5);
        x_opt = fminsearch(objective, x0, options);
        est_pos = reshape(x_opt, num_sensors, 2);
        est_pos = min(max(est_pos, 0), area_size);

        trial_errors(trial,:) = sqrt(sum((est_pos - true_pos).^2, 2));
    end

    all_errors{{n_idx}} = trial_errors(:);
    rmse(n_idx) = sqrt(mean(trial_errors(:).^2));
    mean_error(n_idx) = mean(trial_errors(:));
    fprintf('sigma=%.3f RMSE=%.4f m mean=%.4f m\n', sigma_rss, rmse(n_idx), mean_error(n_idx));
end

%% Save results
results = struct();
results.algorithm = 'Cooperative RSS relative-error SDP-inspired reproduction';
results.noise_levels = noise_levels;
results.rmse = rmse;
results.mean_error = mean_error;
results.errors = vertcat(all_errors{{:}});
results.anchors = anchors;
results.num_trials = num_trials;
results.num_sensors = num_sensors;
results.params = struct('P0', P0, 'path_loss_exp', path_loss_exp, 'd0', d0, ...
    'comm_range', comm_range, 'max_iter', max_iter);

save('cooperative_rss_sdp_results.mat', 'results', 'noise_levels', 'rmse', 'mean_error');

figure('Color', 'w');
semilogy(noise_levels, rmse, 'o-', 'LineWidth', 1.8, 'MarkerSize', 6);
grid on; xlabel('RSS noise standard deviation (dB)'); ylabel('RMSE (m)');
title('Cooperative RSS Localization RMSE');
saveas(gcf, 'cooperative_rss_sdp_rmse.png');

figure('Color', 'w');
err = sort(results.errors(:));
cdf_y = linspace(0, 1, numel(err));
plot(err, cdf_y, 'LineWidth', 1.8);
grid on; xlabel('Localization error (m)'); ylabel('CDF');
title('Localization Error CDF');
saveas(gcf, 'cooperative_rss_sdp_cdf.png');

fprintf('Results saved to cooperative_rss_sdp_results.mat\n');

%% Local functions
function x_est = trilateration_wls(anchors, ranges)
    n = size(anchors, 1);
    A = zeros(n-1, 2);
    b = zeros(n-1, 1);
    for i = 2:n
        A(i-1,:) = 2 * (anchors(i,:) - anchors(1,:));
        b(i-1) = ranges(1)^2 - ranges(i)^2 + sum(anchors(i,:).^2) - sum(anchors(1,:).^2);
    end
    if rank(A) < 2
        x_est = mean(anchors, 1)';
    else
        x_est = A \ b;
    end
end

function cost = cooperative_relative_error_objective(X, anchors, dist_anchor, dist_sensor, link_mask)
    eps_d = 1e-6;
    cost = 0;
    num_anchors = size(anchors, 1);
    num_sensors = size(X, 1);

    for j = 1:num_sensors
        for i = 1:num_anchors
            pred2 = sum((X(j,:) - anchors(i,:)).^2);
            meas2 = max(dist_anchor(i,j)^2, eps_d);
            rel = (pred2 - meas2) / meas2;
            cost = cost + rel^2;
        end
    end

    coop_weight = 0.35;
    for i = 1:num_sensors
        for j = i+1:num_sensors
            if link_mask(i,j)
                pred2 = sum((X(i,:) - X(j,:)).^2);
                meas2 = max(dist_sensor(i,j)^2, eps_d);
                rel = (pred2 - meas2) / meas2;
                cost = cost + coop_weight * rel^2;
            end
        end
    end
end
"""

    def _generate_mle_code(self, params: dict) -> str:
        return rf"""function theta_ml = mle_localization(rss_meas, anchors, params)
%MLE_LOCALIZATION Maximum Likelihood Estimation for RSS-based localization
    if ~isfield(params, 'gamma'), params.gamma = {params.get('path_loss_exp', 3.0)}; end
    if ~isfield(params, 'P0'), params.P0 = -30; end
    if ~isfield(params, 'd0'), params.d0 = 1.0; end
    if ~isfield(params, 'max_iter'), params.max_iter = {int(params.get('max_iterations', 100))}; end
    if ~isfield(params, 'sigma'), params.sigma = {params.get('sigma_noise', 0.1)}; end

    %% Negative log-likelihood objective
    function nll = neg_log_likelihood(theta)
        d = sqrt(sum((anchors - theta'').^2, 2));
        d(d < 0.01) = 0.01;
        rss_pred = params.P0 - 10 * params.gamma * log10(d / params.d0);
        nll = sum((rss_meas - rss_pred).^2) / (2 * params.sigma^2);
    end

    %% Initialize via WLS
    theta0 = mean(anchors, 1)'';

    %% Gradient descent for MLE
    theta = theta0;
    alpha = 0.001;
    for t = 1:params.max_iter
        theta_prev = theta;

        %% Numerical gradient
        h = 1e-6;
        grad = zeros(2, 1);
        for j = 1:2
            theta_plus = theta;
            theta_plus(j) = theta_plus(j) + h;
            theta_minus = theta;
            theta_minus(j) = theta_minus(j) - h;
            grad(j) = (neg_log_likelihood(theta_plus) - neg_log_likelihood(theta_minus)) / (2*h);
        end

        theta = theta - alpha * grad;

        if norm(theta - theta_prev) < 1e-6
            break;
        end
    end

    theta_ml = theta;
end
"""

    def _generate_gd_code(self, params: dict) -> str:
        lr = params.get("learning_rate", 0.01)
        max_iter = int(params.get("max_iterations", 1000))
        tol = params.get("convergence_threshold", 1e-6)
        return rf"""function x_opt = gradient_descent(f, grad_f, x0, params)
%GRADIENT_DESCENT Generic gradient descent optimizer
    if ~isfield(params, 'learning_rate'), params.learning_rate = {lr}; end
    if ~isfield(params, 'max_iter'), params.max_iter = {max_iter}; end
    if ~isfield(params, 'tol'), params.tol = {tol}; end

    x = x0;
    for t = 1:params.max_iter
        g = grad_f(x);
        x_new = x - params.learning_rate * g;

        if norm(x_new - x) < params.tol
            break;
        end
        x = x_new;
    end
    x_opt = x;
end
"""

    def _generate_kalman_code(self, params: dict) -> str:
        return rf"""function [x_est, P_est] = kalman_filter(z, F, H, Q, R, x0, P0)
%KALMAN_FILTER Linear Kalman filter for state estimation
    n_states = size(x0, 1);
    n_steps = size(z, 2);

    x = x0;
    P = P0;
    x_est = zeros(n_states, n_steps);
    P_est = zeros(n_states, n_states, n_steps);

    for k = 1:n_steps
        %% Predict
        x_pred = F * x;
        P_pred = F * P * F'' + Q;

        %% Update
        y = z(:, k) - H * x_pred;
        S = H * P_pred * H'' + R;
        K = P_pred * H'' / S;
        x = x_pred + K * y;
        P = (eye(n_states) - K * H) * P_pred;

        x_est(:, k) = x;
        P_est(:, :, k) = P;
    end
end
"""

    def _generate_ekf_code(self, params: dict) -> str:
        q = params.get("process_noise", 0.01)
        r = params.get("measurement_noise", 0.1)
        dt = params.get("dt", 0.1)
        return rf"""function [x_est, P_est] = ekf_localization(z, x0, P0, params)
%EKF_LOCALIZATION Extended Kalman Filter for nonlinear state estimation
    if ~isfield(params, 'Q'), params.Q = {q} * eye(4); end
    if ~isfield(params, 'R'), params.R = {r} * eye(size(z,1)); end
    if ~isfield(params, 'dt'), params.dt = {dt}; end

    n_states = length(x0);
    n_steps = size(z, 2);
    x = x0; P = P0;
    x_est = zeros(n_states, n_steps);

    for k = 1:n_steps
        %% Predict (constant velocity model)
        F = [1 0 params.dt 0; 0 1 0 params.dt; 0 0 1 0; 0 0 0 1];
        x_pred = F * x;
        P_pred = F * P * F' + params.Q;

        %% Update with nonlinear measurement model
        % Measurement: z = [range; bearing] or [range; RSS]
        px = x_pred(1); py = x_pred(2);
        h = [sqrt(px^2 + py^2); atan2(py, px)];
        H = [px/sqrt(px^2+py^2) py/sqrt(px^2+py^2) 0 0;
             -py/(px^2+py^2) px/(px^2+py^2) 0 0];

        y = z(:, k) - h;
        S = H * P_pred * H' + params.R;
        K = P_pred * H' / S;
        x = x_pred + K * y;
        P = (eye(n_states) - K * H) * P_pred;

        x_est(:, k) = x;
    end
end
"""

    def _generate_ukf_code(self, params: dict) -> str:
        alpha = params.get("alpha", 0.001)
        beta = params.get("beta", 2)
        kappa = params.get("kappa", 0)
        q = params.get("process_noise", 0.01)
        r = params.get("measurement_noise", 0.1)
        return rf"""function [x_est, P_est] = ukf_localization(z, x0, P0, f_fun, h_fun, params)
%UKF_LOCALIZATION Unscented Kalman Filter
    n = length(x0);
    alpha = {alpha}; beta = {beta}; kappa = {kappa};
    lambda = alpha^2 * (n + kappa) - n;

    Wm = [lambda/(n+lambda), repmat(1/(2*(n+lambda)), 1, 2*n)];
    Wc = Wm; Wc(1) = Wc(1) + (1 - alpha^2 + beta);

    if ~isfield(params, 'Q'), params.Q = {q} * eye(n); end
    if ~isfield(params, 'R'), params.R = {r} * eye(size(z,1)); end

    n_steps = size(z, 2);
    x = x0; P = P0;
    x_est = zeros(n, n_steps);

    for k = 1:n_steps
        %% Generate sigma points
        L = chol((n+lambda)*P, 'lower');
        X = [x, x + L, x - L];

        %% Predict
        X_pred = zeros(n, 2*n+1);
        for i = 1:2*n+1
            X_pred(:, i) = f_fun(X(:, i));
        end
        x_pred = X_pred * Wm';
        P_pred = zeros(n);
        for i = 1:2*n+1
            P_pred = P_pred + Wc(i) * (X_pred(:,i) - x_pred) * (X_pred(:,i) - x_pred)';
        end
        P_pred = P_pred + params.Q;

        %% Update
        Z_pred = zeros(size(z,1), 2*n+1);
        for i = 1:2*n+1
            Z_pred(:, i) = h_fun(X_pred(:, i));
        end
        z_hat = Z_pred * Wm';
        Pzz = zeros(size(z,1));
        Pxz = zeros(n, size(z,1));
        for i = 1:2*n+1
            dz = Z_pred(:,i) - z_hat;
            dx = X_pred(:,i) - x_pred;
            Pzz = Pzz + Wc(i) * dz * dz';
            Pxz = Pxz + Wc(i) * dx * dz';
        end
        Pzz = Pzz + params.R;
        K = Pxz / Pzz;
        x = x_pred + K * (z(:,k) - z_hat);
        P = P_pred - K * Pzz * K';

        x_est(:, k) = x;
    end
end
"""

    def _generate_pf_code(self, params: dict) -> str:
        n_particles = int(params.get("num_particles", 500))
        q = params.get("process_noise", 0.01)
        r = params.get("measurement_noise", 0.1)
        return rf"""function [x_est, particles] = particle_filter(z, x0, n_states, bounds, params)
%PARTICLE_FILTER Bootstrap particle filter for state estimation
    if ~isfield(params, 'n_particles'), params.n_particles = {n_particles}; end
    if ~isfield(params, 'Q'), params.Q = {q}; end
    if ~isfield(params, 'R'), params.R = {r}; end

    N = params.n_particles;
    n_obs = size(z, 1);
    n_steps = size(z, 2);

    % Initialize particles uniformly in bounds
    particles = zeros(n_states, N);
    for d = 1:n_states
        particles(d, :) = bounds(d,1) + (bounds(d,2) - bounds(d,1)) * rand(1, N);
    end
    weights = ones(1, N) / N;
    x_est = zeros(n_states, n_steps);

    for k = 1:n_steps
        %% Propagate (random walk)
        particles = particles + sqrt(params.Q) * randn(n_states, N);

        %% Update weights
        for i = 1:N
            z_pred = sqrt(sum(particles(:, i).^2));  % range measurement
            log_lik = -0.5 * sum((z(:,k) - z_pred).^2) / params.R;
            weights(i) = weights(i) * exp(log_lik);
        end
        weights = weights / (sum(weights) + 1e-300);

        %% Estimate
        x_est(:, k) = particles * weights';

        %% Resample (systematic)
        if 1 / sum(weights.^2) < N/2
            idx = systematic_resample(weights);
            particles = particles(:, idx);
            weights = ones(1, N) / N;
        end
    end
end

function idx = systematic_resample(w)
    N = length(w);
    u = ((0:N-1) + rand()) / N;
    idx = zeros(1, N);
    cumw = cumsum(w);
    j = 1;
    for i = 1:N
        while j < N && cumw(j) < u(i)
            j = j + 1;
        end
        idx(i) = j;
    end
end
"""

    def _generate_chan_code(self, params: dict) -> str:
        na = int(params.get("num_anchors", 4))
        sigma = params.get("sigma_noise", 0.1)
        return rf"""function x_est = chan_tdoa(rho, anchors)
%CHAN_TDOA Chan's method for TDOA-based localization
%   x_est = chan_tdoa(rho, anchors)
%   rho: TDOA range differences (m), length na-1
%   anchors: anchor positions [na x 2]
    na = size(anchors, 1);
    x1 = anchors(1, :)';

    % Build linear system from TDOA
    A = zeros(na-1, 2);
    b = zeros(na-1, 1);
    for i = 2:na
        ri = anchors(i, :)';
        A(i-1, :) = (ri - x1)';
        d_i1 = norm(ri - x1);
        b(i-1) = 0.5 * (rho(i-1)^2 - norm(ri)^2 + norm(x1)^2);
    end

    % Stage 1: Initial estimate
    x_est = A \\ b;

    % Stage 2: Refined estimate using residuals
    Q = {sigma}^2 * eye(na-1);
    for iter = 1:3
        r = sqrt(sum((anchors - x_est').^2, 2));
        B = diag(1 ./ r(2:end));
        W = B * Q * B;
        x_est = (A' / W * A) \\ (A' / W * b);
    end
end
"""

    def _generate_taylor_ls_code(self, params: dict) -> str:
        na = int(params.get("num_anchors", 4))
        max_iter = int(params.get("max_iter", 20))
        tol = params.get("tol", 1e-6)
        return rf"""function [x_est, n_iter] = taylor_ls_localization(ranges, anchors, x0)
%TAYLOR_LS Taylor-series expansion Least Squares for TOA localization
    if nargin < 3, x0 = mean(anchors, 1)'; end
    x = x0;
    max_iter = {max_iter};
    tol = {tol};

    for n_iter = 1:max_iter
        % Compute ranges from current estimate
        r = sqrt(sum((anchors - x').^2, 2));

        % Jacobian
        H = -(anchors - x') ./ r;

        % Residuals
        dr = ranges - r;

        % Weighted LS update
        W = diag(1 ./ (r.^2));
        dx = (H' * W * H) \\ (H' * W * dr);
        x = x + dx;

        if norm(dx) < tol
            break;
        end
    end
    x_est = x;
end
"""

    def _generate_socp_code(self, params: dict) -> str:
        na = int(params.get("num_anchors", 4))
        noise_bound = params.get("noise_bound", 0.5)
        return rf"""function x_est = socp_localization(ranges, anchors, noise_bound)
%SOCP_LOCALIZATION Second-Order Cone Programming for robust localization
%   Requires CVX toolbox
%   x_est = socp_localization(ranges, anchors, noise_bound)
    na = size(anchors, 1);
    if nargin < 3, noise_bound = {noise_bound}; end

    try
        cvx_begin quiet
            variable x(2)
            variable t(na)
            minimize(sum(t))
            subject to
                for i = 1:na
                    norm(x - anchors(i,:)') <= ranges(i) + noise_bound * t(i);
                    norm(x - anchors(i,:)') >= ranges(i) - noise_bound * t(i);
                    t(i) >= 0;
                    t(i) <= 1;
                end
        cvx_end
        x_est = x;
    catch
        % Fallback: centroid of anchors
        x_est = mean(anchors, 1)';
    end
end
"""

    def _generate_em_code(self, params: dict) -> str:
        nc = int(params.get("num_components", 3))
        max_iter = int(params.get("max_iter", 200))
        tol = params.get("tol", 1e-6)
        return rf"""function [mu, sigma, pi_k, labels] = em_gmm(X, n_components)
%EM_GMM Expectation-Maximization for Gaussian Mixture Models
    if nargin < 2, n_components = {nc}; end
    max_iter = {max_iter};
    tol = {tol};
    [N, D] = size(X);

    % Initialize with K-means
    idx = randi(n_components, N, 1);
    mu = zeros(n_components, D);
    sigma = zeros(D, D, n_components);
    pi_k = zeros(1, n_components);
    for k = 1:n_components
        mask = (idx == k);
        if sum(mask) == 0
            mu(k, :) = X(randi(N), :);
            sigma(:,:,k) = eye(D);
        else
            mu(k, :) = mean(X(mask, :));
            sigma(:,:,k) = cov(X(mask, :)) + 1e-4 * eye(D);
        end
        pi_k(k) = sum(mask) / N;
    end

    for iter = 1:max_iter
        %% E-step
        gamma = zeros(N, n_components);
        for k = 1:n_components
            gamma(:, k) = pi_k(k) * mvnpdf(X, mu(k,:), sigma(:,:,k));
        end
        gamma = gamma ./ (sum(gamma, 2) + 1e-300);

        %% M-step
        Nk = sum(gamma, 1);
        mu_new = zeros(n_components, D);
        for k = 1:n_components
            mu_new(k, :) = gamma(:,k)' * X / Nk(k);
            Xm = X - mu_new(k,:);
            sigma(:,:,k) = (Xm' * (Xm .* gamma(:,k))) / Nk(k) + 1e-4 * eye(D);
        end
        pi_k = Nk / N;
        mu = mu_new;

        if iter > 1 && max(abs(mu_new(:) - mu(:))) < tol
            break;
        end
    end

    [~, labels] = max(gamma, [], 2);
end
"""

    def _generate_coop_loc_code(self, params: dict) -> str:
        na = int(params.get("num_anchors", 4))
        ns = int(params.get("num_sensors", 10))
        sigma = params.get("sigma_noise", 0.1)
        return rf"""function x_est = cooperative_localization(anchor_pos, ranges_a, ranges_s, comm_matrix)
%COOPERATIVE_LOCALIZATION Cooperative localization with anchor + sensor measurements
%   anchor_pos: [na x 2] anchor positions
%   ranges_a: [na x ns] anchor-to-sensor ranges
%   ranges_s: [ns x ns] sensor-to-sensor ranges (0 if no link)
%   comm_matrix: [ns x ns] binary adjacency matrix
    na = size(anchor_pos, 1);
    ns = size(ranges_s, 1);

    % Initialize with centroid
    x_est = 10 * rand(ns, 2);

    % Iterative refinement (Gauss-Newton)
    for iter = 1:50
        J = []; r = [];

        % Anchor-to-sensor residuals
        for j = 1:ns
            for i = 1:na
                if ranges_a(i,j) > 0
                    d = norm(x_est(j,:) - anchor_pos(i,:));
                    if d > 1e-6
                        J_ij = (x_est(j,:) - anchor_pos(i,:)) / d;
                        J = [J; zeros(1,2*(j-1)), J_ij, zeros(1,2*(ns-j))];
                        r = [r; ranges_a(i,j) - d];
                    end
                end
            end
        end

        % Sensor-to-sensor residuals
        for i = 1:ns
            for j = i+1:ns
                if comm_matrix(i,j) > 0 && ranges_s(i,j) > 0
                    d = norm(x_est(i,:) - x_est(j,:));
                    if d > 1e-6
                        J_ij = (x_est(i,:) - x_est(j,:)) / d;
                        row = zeros(1, 2*ns);
                        row(2*i-1:2*i) = J_ij;
                        row(2*j-1:2*j) = -J_ij;
                        J = [J; row];
                        r = [r; ranges_s(i,j) - d];
                    end
                end
            end
        end

        if isempty(J), break; end
        dx = (J' * J + 1e-4 * eye(2*ns)) \ (J' * r);
        x_est = x_est + reshape(dx, 2, ns)';

        if norm(dx) < 1e-6
            break;
        end
    end
end
"""


    def _try_llm_deep_extraction(self, content: str, algo) -> dict:
        """Use LLM for deep algorithm analysis — adaptive to any algorithm."""
        try:
            from deerflow_skills.llm_interface import get_llm
            llm = get_llm()
            if not llm.is_available:
                return None
            paper_text = content[:12000]
            algo_name = algo.algorithm_name or "Unknown"
            params = algo.parameters or {}
            param_str = ", ".join(f"{k}={v}" for k, v in params.items())
            system_prompt = self._build_algo_deep_prompt()
            user_prompt = (
                f"Algorithm: {algo_name}\n"
                f"Parameters: {param_str}\n"
                f"Pseudocode:\n{algo.pseudocode}\n\n"
                f"Paper:\n{paper_text}\n\n"
                "Analyze this algorithm deeply. Output ONLY valid JSON."
            )
            response = llm.chat(system_prompt, user_prompt, temperature=0.3, max_tokens=4096)
            json_text = response.content
            json_text = re.sub(r"^```(?:json)?\s*", "", json_text)
            json_text = re.sub(r"\s*```$", "", json_text)
            return json.loads(json_text)
        except Exception:
            return None

    def _build_algo_deep_prompt(self) -> str:
        return """You are an expert in algorithm analysis for wireless localization and MATLAB reproduction.
Perform DEEP multi-dimensional analysis of the described algorithm. Be specific to THIS algorithm — do not give generic answers.

Output a JSON object with these fields:
{
  "algorithm_family": "What family does this algorithm belong to? Be specific (e.g., 'iterative robust WLS with Huber weighting and SDP relaxation', not just 'optimization'). Explain why.",
  "input_output_spec": "Inputs (data, dimensions, assumptions), Outputs (format, meaning), Internal state",
  "convergence_analysis": "Convergence guarantees, conditions, rate (linear/quadratic/etc.), proof references from the paper",
  "complexity_analysis": "Time complexity per iteration and total. Space complexity. Scalability notes.",
  "assumptions": ["All assumptions the paper makes: noise model, LOS/NLOS model, anchor knowledge, parameter availability, etc."],
  "applicable_scenarios": ["Scenarios where THIS specific algorithm excels vs where it fails. Be specific about SNR regimes, NLOS ratios, network densities."],
  "comparison_with_alternatives": "Compare with the specific baseline methods mentioned in the paper. What are the exact trade-offs?",
  "implementation_pitfalls": ["Common mistakes when implementing THIS specific algorithm: numerical stability, initialization sensitivity, parameter tuning, etc."],
  "extension_ideas": ["3-5 non-obvious extensions grounded in the algorithm's structure and limitations."],
  "localization_problem": "The exact wireless localization task and estimated variables.",
  "measurement_model": "Measurement type and model: RSS/TOA/TDOA/AOA/hybrid, noise, LOS/NLOS, cooperation graph, known/unknown parameters.",
  "algorithm_creation_logic": "A rigorous summary of the invention logic: problem assumptions -> model transformation -> objective/criterion -> approximation or relaxation -> iterative update/solver -> recovery and evaluation. State what is genuinely novel.",
  "creation_logic_issues": ["Any mismatch, missing derivation, unjustified approximation, hidden assumption, or MATLAB implementation risk in the algorithm creation logic."],
  "matlab_applicability": "How to implement the paper faithfully in MATLAB, including required toolboxes, solver alternatives, function/script structure, data outputs, and reproducibility checks.",
  "extracted_parameters": {"param_name": value, ...}
}
For extracted_parameters, extract ALL numerical simulation/environment parameters from the paper: noise levels, number of anchors/sensors, area size, SNR ranges, path loss exponent, transmit power, reference distance, Monte Carlo trial counts, convergence thresholds, NLOS bias values, etc. Use the EXACT numeric values from the paper.
Rules: Every field must be SUBSTANTIVE and specific to this algorithm. Treat this as an arbitrary wireless localization paper, not only RSS or SDP. If faithful MATLAB reproduction needs CVX, Optimization Toolbox, Statistics Toolbox, or a fallback solver, say so. Be technical and precise. Output ONLY JSON."""
    def _verify_consistency(self, algo: AlgorithmExtraction, content: str, sections: dict = None) -> AlgorithmExtraction:
        sections = sections or {}
        # Try LLM deep consistency check first
        llm_result = self._llm_verify_consistency(algo, content)
        if llm_result:
            algo.consistency_score = llm_result.get("overall_consistency_score", 0.8)
            algo.issues = llm_result.get("issues", [])
            algo.step_consistency = llm_result.get("steps_match", {})
            algo.param_consistency = llm_result.get("params_match", {})
            algo.formula_issues = llm_result.get("formula_issues", [])
            algo.algorithm_creation_logic = llm_result.get("algorithm_creation_logic", algo.algorithm_creation_logic)
            algo.creation_logic_issues = llm_result.get("creation_logic_issues", algo.creation_logic_issues)
            algo.matlab_applicability = llm_result.get("matlab_applicability", algo.matlab_applicability)
            return algo
        # Fallback to rule-based
        return self._rule_verify_consistency(algo, content, sections)

    def _fix_consistency_if_needed(
        self, algo: AlgorithmExtraction, content: str, config: SkillConfig
    ) -> AlgorithmExtraction:
        """Ask the LLM to revise MATLAB code when consistency checks find mismatches."""
        if not algo.matlab_code:
            return algo
        if algo.consistency_score >= 0.95 and not algo.issues and not algo.formula_issues:
            return algo
        try:
            from deerflow_skills.llm_interface import get_llm
            llm = get_llm()
            if not llm.is_available:
                return algo

            issues = "\n".join(f"- {item}" for item in (algo.issues or [])) or "- none"
            formulas = "\n".join(f"- {item}" for item in (algo.formula_issues or [])) or "- none"
            params = json.dumps(algo.param_consistency or {}, ensure_ascii=False, indent=2)
            steps = json.dumps(algo.step_consistency or {}, ensure_ascii=False, indent=2)
            system_prompt = """You are an expert MATLAB reproduction engineer for wireless localization papers.
Revise the provided MATLAB code so it matches the paper's algorithm, parameters, formulas, simulation setup, and output fields.
Return ONLY complete MATLAB code. No markdown fences, no explanation."""
            user_prompt = f"""Fix the MATLAB code according to the consistency audit.

PAPER EXCERPT:
{content[:12000]}

ALGORITHM:
{algo.algorithm_name}

PSEUDOCODE:
{algo.pseudocode}

PARAMETER CONSISTENCY:
{params}

STEP CONSISTENCY:
{steps}

FORMULA ISSUES:
{formulas}

OTHER ISSUES:
{issues}

CURRENT MATLAB CODE:
{algo.matlab_code}

Return the complete corrected MATLAB code:"""
            response = llm.chat(system_prompt, user_prompt, temperature=0.15, max_tokens=8192)
            fixed_code = self._extract_matlab_code(response.content)
            if fixed_code and len(fixed_code) > 100:
                if self._is_nonfunctional_matlab_code(fixed_code):
                    console.print("  [yellow]LLM修正结果仍是空壳，已拒绝覆盖原代码[/yellow]")
                    return algo
                if config.params.get("auto_verify", True):
                    fixed_code = self._verify_and_fix_matlab(fixed_code, algo, content, config)
                algo.matlab_code = fixed_code
                console.print("  [green]LLM: 已按一致性检查修正 MATLAB 代码[/green]")
                return algo
        except Exception as e:
            console.print(f"  [yellow]LLM一致性修正失败: {e}[/yellow]")
        return algo

    def _llm_verify_consistency(self, algo: AlgorithmExtraction, content: str) -> dict:
        """Use LLM for deep consistency verification between paper algorithm and generated MATLAB code."""
        try:
            from deerflow_skills.llm_interface import get_llm
            llm = get_llm()
            if not llm.is_available:
                return None

            paper_text = content[:10000]
            matlab_code = algo.matlab_code[:8000] if algo.matlab_code else "N/A"
            params = algo.parameters or {}
            param_str = "\n".join(f"  {k} = {v}" for k, v in params.items())
            pseudocode = algo.pseudocode or "N/A"

            system_prompt = self._build_consistency_check_prompt()
            user_prompt = f"""Verify the consistency between the paper's algorithm description and the generated MATLAB code.

PAPER ALGORITHM DESCRIPTION:
Algorithm Name: {algo.algorithm_name}
Algorithm Family: {algo.algorithm_family or 'N/A'}

PSEUDOCODE / ALGORITHM STEPS:
{pseudocode}

EXTRACTED PARAMETERS:
{param_str}

PAPER EXCERPT:
{paper_text}

GENERATED MATLAB CODE:
{matlab_code}

Perform a detailed consistency check and output ONLY valid JSON."""

            response = llm.chat(system_prompt, user_prompt, temperature=0.2, max_tokens=4096)
            json_text = response.content
            json_text = re.sub(r"^```(?:json)?\s*", "", json_text)
            json_text = re.sub(r"\s*```$", "", json_text)
            result = json.loads(json_text)
            console.print("  [green]LLM: 一致性检查完成[/green]")
            return result
        except Exception as e:
            console.print(f"  [yellow]LLM一致性检查失败: {e}[/yellow]")
            return None

    def _build_consistency_check_prompt(self) -> str:
        return """You are an expert reviewer for wireless localization MATLAB implementations. Your task is to verify that a MATLAB code implementation is consistent with the paper's algorithm description.

Perform the following checks:

1. **Algorithm Steps Consistency**: For each step in the pseudocode/algorithm description, check if the MATLAB code implements it correctly. Rate each step as "matched", "partial", or "missing".

2. **Parameter Consistency**: For each parameter, compare the paper's value with what's used in the MATLAB code. Report any discrepancies.

3. **Formula Consistency**: Check if the mathematical formulas in the MATLAB code match the paper's equations. Report any issues.

4. **Input/Output Consistency**: Verify that the code's inputs and outputs match the paper's description.

5. **Creation Logic Consistency**: Verify the algorithm invention chain. The code must preserve the paper's logic from measurement model to objective, approximation/relaxation, update rules, stopping criteria, and final location recovery. A code file that only implements a generic method with a similar name must be marked as a major mismatch.

6. **Wireless Localization Applicability**: Verify that the MATLAB code is suitable for the paper's localization setting: measurement type, dimensionality, anchor/source geometry, cooperation/NLOS assumptions, and required toolboxes.

Output a JSON object with these fields:
{
  "steps_match": {
    "<step_name>": {"status": "matched|partial|missing", "detail": "explanation"},
    ...
  },
  "params_match": {
    "<param_name>": {"paper_value": "...", "code_value": "...", "status": "matched|mismatched|missing_in_code", "detail": "..."},
    ...
  },
  "formula_issues": ["<issue1>", "<issue2>", ...],
  "overall_consistency_score": 0.0 to 1.0,
  "issues": ["<issue1>", "<issue2>", ...],
  "suggestions": ["<suggestion1>", "<suggestion2>", ...],
  "algorithm_creation_logic": "summary of the paper's design logic and whether the MATLAB code preserves it",
  "creation_logic_issues": ["<logic issue1>", "<logic issue2>", ...],
  "matlab_applicability": "whether the code can be used for this wireless localization paper and what constraints/toolboxes apply"
}

Rules:
- Be specific: cite line numbers or variable names from the MATLAB code
- Distinguish between minor discrepancies (acceptable) and major issues (algorithm-breaking)
- Consider that the MATLAB code may use equivalent but different formulations
- Score 1.0 = perfect match, 0.5 = partial match, 0.0 = completely wrong algorithm
- Output ONLY valid JSON, no other text."""

    def _rule_verify_consistency(self, algo: AlgorithmExtraction, content: str, sections: dict = None) -> AlgorithmExtraction:
        """Rule-based consistency check (fallback when LLM is unavailable)."""
        sections = sections or {}
        issues = []
        score = 0.95

        algo_params = set(algo.parameters.keys())
        for param_name in ["num_anchors", "sigma_noise", "max_iterations"]:
            if param_name not in algo_params:
                issues.append(f"参数 '{param_name}' 在论文中未明确找到，使用默认值")
                score -= 0.05

        text_lower = content.lower()
        if "convergence" not in text_lower:
            issues.append("论文未明确说明收敛条件，代码中使用了默认阈值")
            score -= 0.03

        if "complexity" not in text_lower:
            issues.append("论文未提供算法复杂度分析")
            score -= 0.02

        if "algorithm" not in sections:
            issues.append("未检测到明确的算法章节")
            score -= 0.05

        algo.consistency_score = max(score, 0.0)
        algo.issues = issues
        return algo

    def _save_results(
        self, algo: AlgorithmExtraction, output_path: Optional[str], input_path: Path
    ) -> str:
        if output_path is None:
            output_dir = input_path.parent / f"algorithm_{input_path.stem}"
            output_dir.mkdir(parents=True, exist_ok=True)
        else:
            output_dir = Path(output_path)
            output_dir.mkdir(parents=True, exist_ok=True)

        safe_name = safe_filename(algo.algorithm_name)
        if not safe_name:
            safe_name = "extracted_algo"
        m_file = output_dir / f"{safe_name}.m"
        m_file.write_text(algo.matlab_code, encoding="utf-8")

        issues_text = chr(10).join(f"- {i}" for i in algo.issues) if algo.issues else "No consistency issues found"
        params_table = chr(10).join(f"| {k} | {v} |" for k, v in algo.parameters.items())

        # Deep analysis sections
        assumptions_text = chr(10).join(f"- {a}" for a in algo.assumptions) if algo.assumptions else "- (not analyzed)"
        scenarios_text = chr(10).join(f"- {s}" for s in algo.applicable_scenarios) if algo.applicable_scenarios else "- (not analyzed)"
        pitfalls_text = chr(10).join(f"- {p}" for p in algo.implementation_pitfalls) if algo.implementation_pitfalls else "- (not analyzed)"
        extensions_text = chr(10).join(f"- {e}" for e in algo.extension_ideas) if algo.extension_ideas else "- (not analyzed)"

        # Step consistency table
        step_consistency_text = ""
        if algo.step_consistency:
            for step_name, info in algo.step_consistency.items():
                if isinstance(info, dict):
                    status = info.get("status", "unknown")
                    detail = info.get("detail", "")
                    icon = {"matched": "OK", "partial": "PARTIAL", "missing": "MISSING"}.get(status, "?")
                    step_consistency_text += f"| {step_name} | {icon} | {detail} |\n"
                else:
                    step_consistency_text += f"| {step_name} | {info} | |\n"
        if not step_consistency_text:
            step_consistency_text = "| (not analyzed) | - | - |\n"

        # Parameter consistency table
        param_consistency_text = ""
        if algo.param_consistency:
            for pname, info in algo.param_consistency.items():
                if isinstance(info, dict):
                    paper_val = info.get("paper_value", "N/A")
                    code_val = info.get("code_value", "N/A")
                    status = info.get("status", "unknown")
                    detail = info.get("detail", "")
                    icon = {"matched": "OK", "mismatched": "DIFF", "missing_in_code": "MISSING"}.get(status, "?")
                    param_consistency_text += f"| {pname} | {paper_val} | {code_val} | {icon} | {detail} |\n"
                else:
                    param_consistency_text += f"| {pname} | - | - | {info} | |\n"
        if not param_consistency_text:
            param_consistency_text = "| (not analyzed) | - | - | - | - |\n"

        # Formula issues
        formula_issues_text = chr(10).join(f"- {f}" for f in algo.formula_issues) if algo.formula_issues else "- No formula issues detected"
        creation_logic_issues_text = chr(10).join(f"- {i}" for i in algo.creation_logic_issues) if algo.creation_logic_issues else "- No creation-logic issues detected"

        report = f"""# Algorithm Extraction Report

**Extraction Time**: {datetime.now():%Y-%m-%d %H:%M:%S}
**Source Paper**: {input_path.name}
**Algorithm**: {algo.algorithm_name}
**Family**: {algo.algorithm_family or 'N/A'}
**Consistency Score**: {algo.consistency_score:.0%}

---

## Extracted Parameters

| Parameter | Value |
|-----------|-------|
{params_table}

## Pseudocode

```
{algo.pseudocode}
```

## Input/Output Specification

{algo.input_output_spec or '(not analyzed)'}

## Wireless Localization Model

**Localization problem**: {algo.localization_problem or '(not analyzed)'}

**Measurement model**: {algo.measurement_model or '(not analyzed)'}

## Algorithm Creation Logic

{algo.algorithm_creation_logic or '(not analyzed)'}

### Creation Logic Issues

{creation_logic_issues_text}

## MATLAB Applicability

{algo.matlab_applicability or '(not analyzed)'}

## Complexity Analysis

{algo.complexity_analysis or '(not analyzed)'}

## Convergence Analysis

{algo.convergence_analysis or '(not analyzed)'}

## Assumptions

{assumptions_text}

## Applicable Scenarios

{scenarios_text}

## Comparison with Alternatives

{algo.comparison_with_alternatives or '(not analyzed)'}

## Implementation Pitfalls

{pitfalls_text}

## Extension Ideas

{extensions_text}

---

## Consistency Verification

### Algorithm Steps Consistency

| Step | Status | Detail |
|------|--------|--------|
{step_consistency_text}

### Parameter Consistency

| Parameter | Paper Value | Code Value | Status | Detail |
|-----------|-------------|------------|--------|--------|
{param_consistency_text}

### Formula Issues

{formula_issues_text}

### Issues & Suggestions

{issues_text}

---

## MATLAB Code

Saved to: `{m_file.name}`

---

*Report generated by DeerFlow Algorithm Extraction Skill (v{self.version})*
"""
        report_file = output_dir / "algo_report.md"
        report_file.write_text(report, encoding="utf-8")

        console.print(f"\n  Algorithm code saved to: [bold green]{m_file}[/bold green]")
        console.print(f"  Report saved to: [bold green]{report_file}[/bold green]")
        return str(output_dir), str(m_file)

    def _save_failure_report(
        self, algo: AlgorithmExtraction, output_path: Optional[str], input_path: Path, reason: str
    ) -> Path:
        if output_path is None:
            output_dir = input_path.parent / f"algorithm_{input_path.stem}"
        else:
            output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        issues_text = "\n".join(f"- {i}" for i in algo.issues) if algo.issues else "- (not available)"
        formula_text = "\n".join(f"- {i}" for i in algo.formula_issues) if algo.formula_issues else "- (not available)"
        params_table = "\n".join(f"| {k} | {v} |" for k, v in algo.parameters.items()) or "| - | - |"
        code_excerpt = (algo.matlab_code or "").strip()[:3000]

        report = f"""# Algorithm Extraction Failed

**Extraction Time**: {datetime.now():%Y-%m-%d %H:%M:%S}
**Source Paper**: {input_path.name}
**Algorithm**: {algo.algorithm_name or '(unknown)'}
**Reason**: {reason}
**Consistency Score**: {algo.consistency_score:.0%}

The tool stopped intentionally. It did not save a runnable-looking MATLAB
algorithm because the generated code could not be traced reliably to the paper.

## Extracted Parameters

| Parameter | Value |
|-----------|-------|
{params_table}

## Pseudocode / Algorithm Notes

```text
{algo.pseudocode or '(not available)'}
```

## Creation Logic

{algo.algorithm_creation_logic or '(not available)'}

## Consistency Issues

{issues_text}

## Formula Issues

{formula_text}

## Rejected MATLAB Excerpt

```matlab
{code_excerpt or '% no usable MATLAB code was generated'}
```

## Next Correct Action

- Use a stronger API model or longer-context model for algorithm extraction.
- Manually add the paper equations, simulation table, and solver requirements.
- Re-run extraction after the model can cite the paper-specific measurement model, objective, constraints, and recovery steps.
"""
        report_file = output_dir / "extraction_failed.md"
        report_file.write_text(report, encoding="utf-8")
        console.print(f"  [red]Algorithm extraction stopped: {reason}[/red]")
        console.print(f"  Failure report saved to: [bold yellow]{report_file}[/bold yellow]")
        return report_file
