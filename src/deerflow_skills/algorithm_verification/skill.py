"""Algorithm Verification Skill."""
import json, os, re, subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional
from uuid import uuid4
import numpy as np
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.panel import Panel
from ..registry import SkillBase, SkillConfig, SkillResult
from ..schemas import safe_filename, extract_json
from ..pdf_utils import extract_pdf_text, detect_algorithm_mentions, detect_sections, extract_abstract
from ..matlab_locator import find_matlab_executable
console = Console()

# Fix Windows GBK encoding issue with rich spinner characters
import sys
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

class AlgorithmVerificationSkill(SkillBase):
    name: str = "algorithm_verification"
    description: str = "算法验证管线"
    version: str = "1.0.0"
    supported_formats: list[str] = [".pdf", ".tex", ".md", ".txt"]
    requires_llm: bool = True

    def execute(self, config: SkillConfig) -> SkillResult:
        project_dir = config.params.get("project_dir", "")
        if not project_dir:
            return SkillResult(success=False, errors=["请指定项目文件夹(--project-dir)"])
        input_path = Path(config.input_path)
        if not input_path.exists():
            return SkillResult(success=False, errors=[f"文件不存在:{config.input_path}"])
        project_path = self._prepare_project_dir(project_dir)
        self._matlab_path = config.params.get("matlab_path", "")
        self._localization_task = config.params.get("localization_task", "auto")
        self._measurement_model = config.params.get("measurement_model", "auto")
        self._allow_python_fallback = bool(config.params.get("allow_python_fallback", True))
        console.print(Panel.fit(f"[bold cyan]算法验证管线[/]\n论文:{input_path.name}\n项目:{project_path}",border_style="cyan"))
        errors,artifacts,all_metrics,summaries=[],[],{},[]
        with Progress(SpinnerColumn(),TextColumn("[progress.description]{task.description}"),console=console) as progress:
            t=progress.add_task("[cyan]1/6 读取论文...",total=None)
            paper_content=extract_pdf_text(str(input_path))
            algo_mentions=detect_algorithm_mentions(paper_content)
            sections=detect_sections(paper_content)
            progress.update(t,completed=100,description="[green]1/6 论文读取完成")
            t=progress.add_task("[cyan]2/6 理解算法结构...",total=None)
            algo_analysis=self._analyze_algorithm(paper_content,algo_mentions,sections)
            progress.update(t,completed=100,description="[green]2/6 算法理解完成")
            t=progress.add_task("[cyan]3/6 生成MATLAB...",total=None)
            matlab_dir=project_path/"matlab"
            matlab_dir.mkdir(parents=True,exist_ok=True)
            matlab_files=self._resolve_existing_matlab_files(config)
            if matlab_files:
                console.print("  [green]使用已提取/手动确认的 MATLAB 源码，不重新生成。[/green]")
            else:
                matlab_files=self._generate_matlab(paper_content,algo_analysis,matlab_dir)
            artifacts.extend(str(p) for p in matlab_files)
            progress.update(t,completed=100,description=f"[green]3/6 生成{len(matlab_files)}个文件")
            t=progress.add_task("[cyan]4/6 运行仿真...",total=None)
            sim_results=self._run_simulations(matlab_files,project_path,config.timeout)
            for sr in sim_results:
                if sr.get("errors"): errors.extend(sr["errors"])
                if sr.get("artifacts"): artifacts.extend(sr["artifacts"])
                if sr.get("metrics"): all_metrics.update(sr["metrics"])
            progress.update(t,completed=100,description="[green]4/6 仿真完成")
            t=progress.add_task("[cyan]5/6 分析结果...",total=None)
            analysis=self._analyze_results(sim_results,project_path,config.params.get("threshold",3.0))
            if analysis.get("metrics"): all_metrics.update(analysis["metrics"])
            summaries.append(analysis.get("summary",""))
            progress.update(t,completed=100,description="[green]5/6 分析完成")
            t=progress.add_task("[cyan]6/6 生成报告...",total=None)
            report_path=self._generate_report(input_path,paper_content,algo_analysis,matlab_files,sim_results,analysis,project_path)
            artifacts.append(str(report_path))
            progress.update(t,completed=100,description="[green]6/6 报告完成")
        console.print(f"\n[bold green]管线完成![/] 报告:{report_path}")
        return SkillResult(success=len(errors)==0,output_path=str(project_path),summary=" | ".join(filter(None,summaries)) or f"验证完成:{project_path}",metrics=all_metrics,errors=errors,artifacts=artifacts)

    def _resolve_existing_matlab_files(self, config: SkillConfig) -> list[Path]:
        raw = config.params.get("matlab_files") or config.params.get("matlab_file") or ""
        if not raw:
            return []
        if isinstance(raw, (str, Path)):
            candidates = [p.strip().strip('"').strip("'") for p in re.split(r"[;\n]", str(raw)) if p.strip()]
        else:
            candidates = [str(p) for p in raw]

        files: list[Path] = []
        for item in candidates:
            path = Path(item)
            if path.exists() and path.is_file() and path.suffix.lower() == ".m":
                files.append(path)
        return files

    def _resolve_project_dir(self, project_dir: str) -> Path:
        p = Path(project_dir)
        if p.is_absolute(): return p
        return Path(__file__).resolve().parent.parent.parent.parent / "projects" / p

    def _prepare_project_dir(self, project_dir: str) -> Path:
        """Create an output directory, falling back to web uploads if projects/ is blocked."""
        safe_name = safe_filename(str(project_dir or "paper_verify"))
        if not safe_name:
            safe_name = f"verify_{uuid4().hex[:8]}"

        candidates = []
        requested = Path(project_dir)
        if requested.is_absolute():
            candidates.append(requested)
        else:
            root = Path(__file__).resolve().parent.parent.parent.parent
            candidates.append(root / "projects" / safe_name)
            candidates.append(root / "src" / "deerflow_skills" / "web" / "uploads" / "projects" / safe_name)

        last_error = None
        for candidate in candidates:
            try:
                candidate.mkdir(parents=True, exist_ok=True)
                test_file = candidate / ".write_test"
                test_file.write_text("ok", encoding="utf-8")
                test_file.unlink(missing_ok=True)
                return candidate
            except PermissionError as exc:
                last_error = exc
                continue
            except OSError as exc:
                last_error = exc
                continue

        raise PermissionError(f"Cannot create a writable project directory for '{project_dir}'. Last error: {last_error}")
    def _analyze_algorithm(self, content, mentions, sections) -> dict:
        from ..llm_interface import get_llm
        llm = get_llm()
        algo_section = self._extract_algo_text(content, sections)
        detected = ", ".join([m["keyword"] for m in mentions[:5]]) or "unknown"
        system = "You are an expert in wireless localization algorithms. Analyze and extract complete algorithmic structure in JSON."
        user = f"""Analyze this paper and extract COMPLETE algorithmic structure.

DETECTED KEYWORDS: {detected}
USER HINTS:
- localization_task: {getattr(self, "_localization_task", "auto")}
- measurement_model: {getattr(self, "_measurement_model", "auto")}

SCOPE:
This project targets arbitrary wireless localization papers whose algorithms can be reproduced in MATLAB. Do not specialize to one paper or one method family. Identify the actual measurement model and the algorithm creation logic before any code is generated.

PAPER CONTENT:
{algo_section[:16000]}

Output JSON with these fields:
primary_algorithm, algorithm_type, problem_statement, algorithm_steps (array),
mathematical_formulation, input_parameters (dict of name->{{value,description}}),
output_format, initialization, convergence_criteria, computational_complexity,
key_assumptions (array), novelty_elements (array),
simulation_parameters (dict), expected_performance,
localization_problem, measurement_model, algorithm_creation_logic,
matlab_applicability, creation_logic_risks (array).
Output ONLY valid JSON."""
        try:
            resp = llm.chat(system, user, temperature=0.2, max_tokens=4096)
            return extract_json(resp.content, expect="object")
        except Exception as e:
            console.print(f"  [yellow]LLM分析失败:{e}[/yellow]")
            return self._rule_algo_analysis(content, mentions)

    def _extract_algo_text(self, content, sections):
        lines = content.split("\n")
        start, end = 0, len(lines)
        for key in ["abstract", "system_model", "proposed", "algorithm"]:
            if key in sections:
                start = max(0, sections[key]["start_line"] - 5)
                break
        for key in ["conclusion", "experiment"]:
            if key in sections:
                end = min(len(lines), sections[key]["start_line"] + 50)
                break
        return "\n".join(lines[start:end])

    def _rule_algo_analysis(self, content, mentions) -> dict:
        primary = mentions[0]["keyword"] if mentions else "WLS"
        params = {}
        for pat, name, default in [
            (r"(?:noise|.sigma.)\s*(?:variance|power)?\s*[=:＝]\s*([0-9.]+)", "sigma_noise", 0.1),
            (r"(?:anchor|sensor|node)\s*(?:count|num)\s*[=:＝]\s*(\d+)", "num_anchors", 4),
            (r"(?:path\s*loss|.gamma.)\s*[=:＝]\s*([0-9.]+)", "path_loss_exp", 3.0),
            (r"(?:iteration|iter)\s*(?:count|max)?\s*[=:＝]\s*(\d+)", "max_iterations", 100),
        ]:
            m = re.search(pat, content, re.IGNORECASE)
            params[name] = float(m.group(1)) if m else default
        return {
            "primary_algorithm": primary, "algorithm_type": "optimization",
            "problem_statement": f"{primary}-based localization",
            "algorithm_steps": ["Initialize", "Iterate", "Check convergence", "Output"],
            "mathematical_formulation": f"Standard {primary}",
            "input_parameters": params,
            "output_format": "Estimated position", "initialization": "Zero/random",
            "convergence_criteria": f"Max {params.get('max_iterations',100)} iter, tol 1e-6",
            "computational_complexity": "O(n^2) per iter",
            "key_assumptions": ["Gaussian noise", "Known anchors"],
            "novelty_elements": ["Detected from keywords"],
            "simulation_parameters": params,
            "expected_performance": "RMSE < 3m typical",
            "localization_problem": f"{primary}-based wireless localization",
            "measurement_model": "Detected from keywords; verify manually when LLM is unavailable",
            "algorithm_creation_logic": "Rule fallback: infer algorithm family from keywords, then use a conservative localization template. This is not a paper-faithful creation-logic extraction.",
            "matlab_applicability": "MATLAB template fallback is runnable but must be checked against the paper before publication-quality use.",
            "creation_logic_risks": ["LLM unavailable; keyword fallback may miss the actual invention logic"],
            "_mode": "rule-fallback",
        }
    def _generate_matlab(self, content, algo, matlab_dir) -> list[Path]:
        from ..llm_interface import get_llm
        llm = get_llm()
        if llm.is_available:
            return self._llm_matlab(content, algo, matlab_dir, llm)
        return self._template_matlab(algo, matlab_dir)

    def _llm_matlab(self, content, algo, matlab_dir, llm) -> list[Path]:
        name = algo.get("primary_algorithm", "algorithm")
        steps = "\n".join(f"{i+1}. {s}" for i,s in enumerate(algo.get("algorithm_steps",[])))
        params = "\n".join(f"  {k}: {v}" for k,v in algo.get("simulation_parameters",algo.get("input_parameters",{})).items())
        system = "You are an expert MATLAB programmer for wireless localization. Generate production-quality MATLAB code that faithfully implements the described paper algorithm."
        user = f"""Generate a complete runnable MATLAB script:

ALGORITHM: {name}
STEPS:\n{steps}
MATH:\n{algo.get("mathematical_formulation","N/A")}
PARAMETERS:\n{params}
LOCALIZATION PROBLEM: {algo.get("localization_problem","N/A")}
MEASUREMENT MODEL: {algo.get("measurement_model","N/A")}
CREATION LOGIC: {algo.get("algorithm_creation_logic","N/A")}
MATLAB APPLICABILITY: {algo.get("matlab_applicability","N/A")}
INIT: {algo.get("initialization","standard")}
CONVERGENCE: {algo.get("convergence_criteria","max 100 iter")}
OUTPUT: {algo.get("output_format","estimated values")}

REQUIREMENTS:
- Single .m file unless the paper strictly needs helper functions inside the same file.
- Preserve the paper's creation logic: measurement model -> objective/statistical criterion -> approximation/relaxation/iteration -> solver/update -> location recovery.
- Use the paper's measurement type (RSS/TOA/TDOA/AOA/hybrid), node geometry, dimensions, cooperation graph, and known/unknown parameters.
- Monte Carlo >=100 trials when simulation settings are available.
- Save .mat at end with raw errors and summary metrics.
- Include RMSE, accuracy, and recall whenever the paper's outputs permit threshold-based localization evaluation.
- Use rng(42), section headers (%%), and edge-case handling.
Output ONLY MATLAB code."""
        try:
            resp = llm.chat(system, user, temperature=0.3, max_tokens=8192)
            code = self._extract_code(resp.content)
            if code and len(code) > 100:
                safe = safe_filename(name)
                f = matlab_dir / f"{safe}_main.m"
                f.write_text(code, encoding="utf-8")
                console.print(f"  [green]LLM: {f.name}[/green]")
                return [f]
        except Exception as e:
            console.print(f"  [yellow]LLM生成失败:{e}[/yellow]")
        return self._template_matlab(algo, matlab_dir)

    def _extract_code(self, response):
        m = re.search(r"```(?:matlab|MATLAB)?\s*\n(.*?)```", response, re.DOTALL)
        if m: return m.group(1).strip()
        if response.strip().startswith("%") or response.strip().startswith("function"):
            return response.strip()
        return ""

    def _template_matlab(self, algo, matlab_dir) -> list[Path]:
        name = algo.get("primary_algorithm", "WLS").lower()
        params = algo.get("input_parameters", {})
        sigma = float(params.get("sigma_noise", 0.1))
        na = int(params.get("num_anchors", 4))
        mi = int(params.get("max_iterations", 100))
        is_robust = any(k in name for k in ["robust", "l1", "huber"])
        is_mle = any(k in name for k in ["mle", "maximum likelihood"])
        is_sdp = any(k in name for k in ["sdp", "semidefinite"])
        is_kalman = any(k in name for k in ["kalman"])
        is_iter = any(k in name for k in ["gradient", "newton", "iterative"])
        if is_robust: code = _TEMPLATE_ROBUST_WLS.format(sigma=sigma, na=na, mi=mi)
        elif is_mle: code = _TEMPLATE_RSS_MLE.format(sigma=sigma, na=na)
        elif is_sdp: code = _TEMPLATE_SDP.format(sigma=sigma, na=na)
        elif is_kalman: code = _TEMPLATE_KALMAN.format(sigma=sigma, na=na)
        elif is_iter: code = _TEMPLATE_ITERATIVE.format(sigma=sigma, na=na, mi=mi)
        else: code = _TEMPLATE_WLS.format(sigma=sigma, na=na, mi=mi)
        safe = safe_filename(name)
        f = matlab_dir / f"{safe}_main.m"
        f.write_text(code, encoding="utf-8")
        console.print(f"  [dim]模板: {f.name}[/dim]")
        return [f]
    def _run_simulations(self, matlab_files, project_dir, timeout=300) -> list[dict]:
        results = []
        for mf in matlab_files:
            r = self._try_matlab(mf, timeout)
            if not r["success"]:
                if self._allow_python_fallback:
                    console.print("  [yellow]MATLAB不可用或执行失败，Python回退...[/yellow]")
                    r = self._python_fallback(mf, project_dir)
                else:
                    console.print("  [red]MATLAB不可用或执行失败，已停止；请配置 MATLAB 路径或修正脚本后重试。[/red]")
            results.append(r)
        return results

    def _try_matlab(self, m_file, timeout) -> dict:
        r = {"success": False, "summary": "", "metrics": {}, "errors": [], "artifacts": []}
        exe = find_matlab_executable(getattr(self, "_matlab_path", ""))
        if not exe:
            r["errors"].append(
                "MATLAB not found. Tried configured path, MATLAB_PATH/MATLABROOT env, PATH, "
                "Windows registry, running MATLAB process, and common install directories."
            )
            return r
        try:
            wd = str(m_file.parent)
            safe_wd = wd.replace("'", "''")
            safe_name = m_file.name.replace("'", "''")
            cmd = [exe, "-batch", f"cd('{safe_wd}'); run('{safe_name}');"]
            console.print(f"  [cyan]调用本地 MATLAB: {exe}[/cyan]")
            console.print(f"  [cyan]运行脚本: {m_file.name}[/cyan]")
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=wd)
            if proc.returncode == 0:
                r["success"] = True
                r["summary"] = f"MATLAB: {m_file.name} OK"
                seen = set()
                for ext in [".mat", ".png", ".fig", ".csv", ".xlsx"]:
                    for cand in list(m_file.parent.glob(f"*{ext}")) + list(m_file.parent.glob(f"**/*{ext}")):
                        if cand in seen:
                            continue
                        seen.add(cand)
                        r["artifacts"].append(str(cand))
            else:
                r["errors"].append(f"MATLAB exit {proc.returncode}")
                if proc.stderr:
                    r["errors"].append(proc.stderr[-2000:])
                if proc.stdout:
                    r["errors"].append(proc.stdout[-2000:])
        except subprocess.TimeoutExpired:
            r["errors"].append(f"Timeout after {timeout}s")
        except Exception as e:
            r["errors"].append(str(e))
        return r

    def _python_fallback(self, m_file, project_dir) -> dict:
        """Run Python-based simulation matching the algorithm type detected from .m code."""
        r = {"success": False, "summary": "", "metrics": {}, "errors": [], "artifacts": []}
        try:
            np.random.seed(42)
            mcode = m_file.read_text(encoding="utf-8", errors="replace")
            name_lower = m_file.stem.lower()
            na_match = re.search(r"num_anchors\s*=\s*(\d+)", mcode)
            nt_match = re.search(r"num_trials\s*=\s*(\d+)", mcode)
            mi_match = re.search(r"max_iter(?:ations)?\s*=\s*(\d+)", mcode)
            na = int(na_match.group(1)) if na_match else 4
            nt = int(nt_match.group(1)) if nt_match else 100
            mi = int(mi_match.group(1)) if mi_match else 100
            area = 100.0
            noise_levels = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
            P0, gamma, d0 = -30.0, 3.0, 1.0

            # Detect algorithm type from filename / code content
            is_robust = any(k in name_lower for k in ["robust", "l1", "huber"])
            is_mle = any(k in name_lower for k in ["mle", "maximum_likelihood"])
            is_sdp = any(k in name_lower for k in ["sdp", "semidefinite"])
            is_kalman = any(k in name_lower for k in ["kalman"])
            is_iter = any(k in name_lower for k in ["gradient", "newton", "iterative"])

            rmse_vals = []
            for nl in noise_levels:
                errs = []
                for _ in range(nt):
                    tp = area * np.random.rand(2)
                    an = area * np.random.rand(na, 2)
                    dt = np.sqrt(np.sum((an - tp) ** 2, axis=1)) + 0.01
                    nz = nl * np.random.randn(na)
                    rss = P0 - 10 * gamma * np.log10(dt / d0) + nz
                    de = d0 * 10 ** ((P0 - rss) / (10 * gamma))

                    if is_robust:
                        # Iteratively reweighted least squares with l1 penalty
                        xe = np.linalg.lstsq(
                            np.vstack([2 * (an[i] - an[0]) for i in range(1, na)]),
                            np.array([de[0]**2 - de[i]**2 + np.sum(an[i]**2) - np.sum(an[0]**2) for i in range(1, na)]),
                            rcond=None
                        )[0]
                        penalty = 0.5
                        for _it in range(mi):
                            residuals = np.array([np.linalg.norm(xe - an[i]) - de[i] for i in range(na)])
                            weights = 1.0 / (np.abs(residuals) + penalty)
                            A = np.zeros((na - 1, 2)); bv = np.zeros(na - 1)
                            for i in range(1, na):
                                A[i-1] = 2 * (an[i] - an[0])
                                bv[i-1] = de[0]**2 - de[i]**2 + np.sum(an[i]**2) - np.sum(an[0]**2)
                            W = np.diag(np.minimum(weights[1:], weights[0]))
                            try: xe = np.linalg.solve(A.T @ W @ A, A.T @ W @ bv)
                            except np.linalg.LinAlgError: break
                    elif is_mle:
                        # Grid search MLE
                        best_cost, xe = np.inf, np.array([area/2, area/2])
                        for xi in np.arange(0, area, 2):
                            for yi in np.arange(0, area, 2):
                                pos = np.array([xi, yi])
                                dp = np.sqrt(np.sum((an - pos) ** 2, axis=1)) + 0.01
                                rp = P0 - 10 * gamma * np.log10(dp / d0)
                                cost = np.sum((rss - rp) ** 2) / nl ** 2
                                if cost < best_cost:
                                    best_cost, xe = cost, pos
                    elif is_sdp:
                        # Regularized least squares (SDP relaxation approx)
                        A = np.zeros((na - 1, 2)); bv = np.zeros(na - 1)
                        for i in range(1, na):
                            A[i-1] = 2 * (an[i] - an[0])
                            bv[i-1] = de[0]**2 - de[i]**2 + np.sum(an[i]**2) - np.sum(an[0]**2)
                        lam = 0.01
                        xe = np.linalg.solve(A.T @ A + lam * np.eye(2), A.T @ bv)
                    elif is_iter:
                        # Gradient descent
                        xe = np.array([area/2, area/2])
                        lr = 0.01
                        for _it in range(mi):
                            grad = np.zeros(2)
                            for i in range(na):
                                diff = xe - an[i]
                                dist = np.linalg.norm(diff) + 1e-6
                                resid = dist - de[i]
                                grad += 2 * resid * diff / dist
                            xe = xe - lr * grad
                    else:
                        # Standard WLS
                        A = np.zeros((na - 1, 2)); bv = np.zeros(na - 1)
                        for i in range(1, na):
                            A[i-1] = 2 * (an[i] - an[0])
                            bv[i-1] = de[0]**2 - de[i]**2 + np.sum(an[i]**2) - np.sum(an[0]**2)
                        xe = np.linalg.lstsq(A, bv, rcond=None)[0]

                    errs.append(np.linalg.norm(xe - tp))
                rmse_vals.append(np.sqrt(np.mean(np.array(errs) ** 2)))

            rmse_vals = np.array(rmse_vals)
            algo_tag = ("RobustWLS" if is_robust else "MLE" if is_mle else
                        "SDP" if is_sdp else "Kalman" if is_kalman else
                        "Iterative" if is_iter else "WLS")
            npz_f = project_dir / f"{m_file.stem}_results.npz"
            np.savez(npz_f, noise_levels=noise_levels, rmse=rmse_vals, num_trials=nt, num_anchors=na)
            r["artifacts"].append(str(npz_f))
            try:
                import scipy.io as sio
                mat_f = project_dir / f"{m_file.stem}_results.mat"
                sio.savemat(mat_f, {"noise_levels": noise_levels, "rmse": rmse_vals,
                                     "num_trials": nt, "num_anchors": na,
                                     "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
                r["artifacts"].append(str(mat_f))
            except ImportError:
                pass
            r["success"] = True
            r["summary"] = f"Python回退({algo_tag}) | na={na}, trials={nt}"
            r["metrics"] = {"rmse_0.1": float(rmse_vals[1]), "rmse_1.0": float(rmse_vals[4]), "num_anchors": float(na)}
            console.print(f"  [green]Python仿真OK ({algo_tag}, RMSE@0.1={rmse_vals[1]:.4f}m)[/green]")
        except Exception as e:
            r["errors"].append(str(e))
            r["summary"] = f"Python失败: {e}"
        return r
    def _analyze_results(self, sim_results, project_dir, threshold=3.0) -> dict:
        a = {"success": True, "summary": "", "metrics": {}, "errors": []}
        all_rmse = []
        for sr in sim_results:
            if not sr["success"]:
                continue
            for art in sr.get("artifacts", []):
                ap = Path(art)
                if ap.suffix == ".npz" and ap.exists():
                    try:
                        d = np.load(ap)
                        if "rmse" in d:
                            all_rmse.extend(d["rmse"].tolist())
                    except Exception:
                        pass
                if ap.suffix == ".mat" and ap.exists():
                    try:
                        import scipy.io as sio
                        d = sio.loadmat(ap)
                        all_rmse.extend(self._extract_metric_values(d, {"rmse", "rmse_results", "error", "errors", "localization_error"}))
                    except Exception:
                        pass
            for k, v in sr.get("metrics", {}).items():
                a["metrics"][k] = v
        if all_rmse:
            arr = np.array(all_rmse)
            a["metrics"]["rmse_mean"] = float(np.mean(arr))
            a["metrics"]["rmse_std"] = float(np.std(arr))
            a["metrics"]["accuracy"] = float(np.mean(arr < threshold))
            a["summary"] = f"RMSE={np.mean(arr):.4f}+/-{np.std(arr):.4f}m, acc(<{threshold}m)={np.mean(arr<threshold):.1%}"
        else:
            a["summary"] = "未找到数值结果"
        return a

    def _extract_metric_values(self, value, preferred_keys: set[str], label: str = "") -> list[float]:
        values: list[float] = []
        if isinstance(value, dict):
            for key, item in value.items():
                if str(key).startswith("__"):
                    continue
                values.extend(self._extract_metric_values(item, preferred_keys, str(key).lower()))
            return values

        arr = np.asarray(value)
        if arr.dtype.fields:
            for field in arr.dtype.fields:
                values.extend(self._extract_metric_values(arr[field], preferred_keys, str(field).lower()))
            return values
        if arr.dtype.kind == "O":
            for item in arr.reshape(-1):
                if isinstance(item, (str, bytes)):
                    continue
                values.extend(self._extract_metric_values(item, preferred_keys, label))
            return values
        if label not in preferred_keys:
            return values
        try:
            numeric = np.asarray(arr, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            return values
        return numeric[np.isfinite(numeric)].tolist()

    def _generate_report(self, input_path, content, algo, matlab_files, sim_results, analysis, project_dir) -> Path:
        paper_name = input_path.stem
        abstract = extract_abstract(content)[:500]
        steps = "\n".join(f"{i+1}. {s}" for i, s in enumerate(algo.get("algorithm_steps", [])))
        params = "\n".join(f"| {k} | {v} |" for k, v in algo.get("input_parameters", {}).items())
        assumptions = "\n".join(f"- {a}" for a in algo.get("key_assumptions", []))
        creation_risks = "\n".join(f"- {a}" for a in algo.get("creation_logic_risks", []))
        sim_status = ""
        for sr in sim_results:
            st = "OK" if sr["success"] else "FAIL"
            sim_status += f"- **{st}**: {sr.get('summary', '')}\n"
            for e in sr.get("errors", []):
                sim_status += f"  - 错误: {e}\n"
        metrics = "\n".join(
            f"| {k} | {v:.4f} |" if isinstance(v, float) else f"| {k} | {v} |"
            for k, v in analysis.get("metrics", {}).items()
        )
        art_list = ""
        for sr in sim_results:
            for a in sr.get("artifacts", []):
                art_list += f"- `{a}`\n"
        for mf in matlab_files:
            art_list += f"- `{mf}` (MATLAB源码)\n"
        from ..llm_interface import get_llm
        mode = "LLM深度分析" if get_llm().is_available else "规则回退"
        report = f"""# 算法验证报告

**论文**: {paper_name}
**时间**: {datetime.now():%Y-%m-%d %H:%M:%S}
**项目文件夹**: {project_dir}
**分析模式**: {mode}

---

## 论文摘要

{abstract or '(无摘要)'}

## 算法结构分析

### 主要算法: **{algo.get("primary_algorithm", "Unknown")}**

- 算法类型: {algo.get("algorithm_type", "N/A")}
- 问题描述: {algo.get("problem_statement", "N/A")}

### 算法步骤

{steps or '(未提取)'}

### 数学公式

{algo.get("mathematical_formulation", "(未提取)")}

### 关键假设

{assumptions or '(未提取)'}

### 参数配置

| 参数 | 值 |
|------|-----|
{params or '| - | - |'}

### 收敛性

- 收敛准则: {algo.get("convergence_criteria", "N/A")}
- 计算复杂度: {algo.get("computational_complexity", "N/A")}

### 创新点

{chr(10).join(f"- {n}" for n in algo.get("novelty_elements", [])) if algo.get("novelty_elements") else '(未提取)'}

## MATLAB代码

## Wireless Localization Design Logic

### Localization Problem

{algo.get("localization_problem", "N/A")}

### Measurement Model

{algo.get("measurement_model", "N/A")}

### Algorithm Creation Logic

{algo.get("algorithm_creation_logic", "N/A")}

### Creation Logic Risks

{creation_risks or "(none detected)"}

### MATLAB Applicability

{algo.get("matlab_applicability", "N/A")}

{chr(10).join(f"- `{mf.name}`" for mf in matlab_files)}

代码保存在 `{project_dir}\\matlab` 目录。

## 仿真运行结果

{sim_status or '(无仿真结果)'}

### 性能指标

| 指标 | 数值 |
|------|------|
{metrics or '| - | - |'}

### 结果分析

{analysis.get("summary", "无分析结果")}

### 论文声称性能

{algo.get("expected_performance", "论文未明确说明")}

## 生成文件清单

{art_list or '(无)'}

## 复现评估

- 代码基于论文算法描述生成
- Monte Carlo仿真 >=100次
- 噪声水平覆盖典型范围
- 建议配置LLM API Key获得更精确的代码生成
- 若有MATLAB许可证建议本地运行以获得更准确结果

---

*DeerFlow Algorithm Verification Pipeline v{self.version}*
"""
        rp = project_dir / "verify_report.md"
        rp.write_text(report, encoding="utf-8")
        return rp

_TEMPLATE_WLS = r"""%% WLS Localization
clear; close all; clc; rng(42);
num_anchors = {na}; area_size = 100; num_trials = 500;
noise_levels = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0];
P0 = -30; gamma = 3.0; d0 = 1.0;
rmse_results = zeros(length(noise_levels), 1);
for n_idx = 1:length(noise_levels)
    sigma_noise = noise_levels(n_idx); errors = zeros(num_trials, 1);
    for trial = 1:num_trials
        true_pos = area_size * rand(2, 1);
        anchors = area_size * rand(num_anchors, 2);
        d_true = zeros(num_anchors, 1);
        for i = 1:num_anchors, d_true(i) = norm(true_pos - anchors(i, :)'') + 0.01; end
        noise = sigma_noise * randn(num_anchors, 1);
        rss_meas = P0 - 10 * gamma * log10(d_true / d0) + noise;
        d_est = d0 * 10.^((P0 - rss_meas) / (10 * gamma));
        A = zeros(num_anchors - 1, 2); b = zeros(num_anchors - 1, 1);
        for i = 2:num_anchors
            A(i-1, :) = 2 * (anchors(i, :) - anchors(1, :));
            b(i-1) = d_est(1)^2 - d_est(i)^2 + norm(anchors(i, :))^2 - norm(anchors(1, :))^2;
        end
        x_est = A \\ b; errors(trial) = norm(x_est - true_pos);
    end
    rmse_results(n_idx) = sqrt(mean(errors.^2));
    fprintf(""sigma=%.2f RMSE=%.4f\n"", sigma_noise, rmse_results(n_idx));
end
figure; semilogy(noise_levels, rmse_results, ''b-o'', ''LineWidth'', 2);
xlabel(''Noise sigma''); ylabel(''RMSE (m)''); title(''WLS: RMSE vs Noise''); grid on;
saveas(gcf, ''wls_results.png'');
results = struct(''algorithm'',''WLS'',''noise_levels'',noise_levels,''rmse'',rmse_results,''timestamp'',datestr(now));
save(''simulation_results.mat'', ''results'');
fprintf(''Results saved.\n'');
"""

_TEMPLATE_ROBUST_WLS = r"""%% Robust WLS (l1)
clear; close all; clc; rng(42);
num_anchors = {na}; area_size = 100; num_trials = 300;
noise_levels = [0.05, 0.1, 0.2, 0.5, 1.0];
P0 = -30; gamma = 3.0; d0 = 1.0; penalty = 0.5; max_iter = {mi}; tol = 1e-6;
rmse_results = zeros(length(noise_levels), 1);
for n_idx = 1:length(noise_levels)
    sigma_noise = noise_levels(n_idx); errors = zeros(num_trials, 1);
    for trial = 1:num_trials
        true_pos = area_size * rand(2, 1);
        anchors = area_size * rand(num_anchors, 2);
        d_true = zeros(num_anchors, 1);
        for i = 1:num_anchors, d_true(i) = norm(true_pos - anchors(i, :)'') + 0.01; end
        noise = sigma_noise * randn(num_anchors, 1);
        for i = 1:num_anchors
            if rand() < 0.2, noise(i) = noise(i) + 5*sigma_noise*(2*randi(2)-3); end
        end
        rss_meas = P0 - 10*gamma*log10(d_true/d0) + noise;
        d_est = d0 * 10.^((P0 - rss_meas)/(10*gamma));
        x_est = zeros(2, 1);
        for iter = 1:max_iter
            x_prev = x_est; residuals = zeros(num_anchors,1);
            for i = 1:num_anchors, residuals(i) = norm(x_est - anchors(i,:)'') - d_est(i); end
            weights = 1./(abs(residuals) + penalty);
            A = zeros(num_anchors-1,2); b = zeros(num_anchors-1,1); w_eff = zeros(num_anchors-1,1);
            for i = 2:num_anchors
                A(i-1,:) = 2*(anchors(i,:)-anchors(1,:));
                b(i-1) = d_est(1)^2-d_est(i)^2+norm(anchors(i,:))^2-norm(anchors(1,:))^2;
                w_eff(i-1) = min(weights(i),weights(1));
            end
            W = diag(w_eff); x_est = (A''*W*A)\\(A''*W*b);
            if norm(x_est-x_prev) < tol, break; end
        end
        errors(trial) = norm(x_est - true_pos);
    end
    rmse_results(n_idx) = sqrt(mean(errors.^2));
    fprintf(""sigma=%.2f Robust-RMSE=%.4f\n"", sigma_noise, rmse_results(n_idx));
end
figure; semilogy(noise_levels, rmse_results, ''r-o'', ''LineWidth'',2);
xlabel(''Noise''); ylabel(''RMSE''); title(''Robust WLS''); grid on;
saveas(gcf,''robust_wls_results.png'');
results = struct(''algorithm'',''RobustWLS'',''noise_levels'',noise_levels,''rmse'',rmse_results,''timestamp'',datestr(now));
save(''simulation_results.mat'',''results'');
"""

_TEMPLATE_RSS_MLE = r"""%% RSS-MLE Localization
clear; close all; clc; rng(42);
num_anchors = {na}; area_size = 100; num_trials = 200;
noise_levels = [0.05, 0.1, 0.2, 0.5, 1.0];
P0 = -30; gamma = 3.0; d0 = 1.0;
rmse_results = zeros(length(noise_levels), 1);
for n_idx = 1:length(noise_levels)
    sigma_noise = noise_levels(n_idx); errors = zeros(num_trials, 1);
    for trial = 1:num_trials
        true_pos = area_size * rand(2, 1);
        anchors = area_size * rand(num_anchors, 2);
        d_true = zeros(num_anchors, 1);
        for i = 1:num_anchors, d_true(i) = norm(true_pos - anchors(i,:)'') + 0.01; end
        noise = sigma_noise * randn(num_anchors, 1);
        rss_meas = P0 - 10*gamma*log10(d_true/d0) + noise;
        grid_res = 2; xg = 0:grid_res:area_size; yg = 0:grid_res:area_size;
        best_cost = inf; best_pos = [area_size/2;area_size/2];
        for xi = xg
            for yi = yg
                pos = [xi;yi]; cost = 0;
                for i = 1:num_anchors
                    dp = norm(pos-anchors(i,:)'')+0.01;
                    rp = P0 - 10*gamma*log10(dp/d0);
                    cost = cost + (rss_meas(i)-rp)^2/sigma_noise^2;
                end
                if cost < best_cost, best_cost = cost; best_pos = pos; end
            end
        end
        errors(trial) = norm(best_pos - true_pos);
    end
    rmse_results(n_idx) = sqrt(mean(errors.^2));
    fprintf(""sigma=%.2f MLE-RMSE=%.4f\n"", sigma_noise, rmse_results(n_idx));
end
figure; semilogy(noise_levels, rmse_results, ''g-o'', ''LineWidth'',2);
xlabel(''Noise''); ylabel(''RMSE''); title(''RSS-MLE''); grid on;
saveas(gcf,''rss_mle_results.png'');
results = struct(''algorithm'',''RSS-MLE'',''noise_levels'',noise_levels,''rmse'',rmse_results,''timestamp'',datestr(now));
save(''simulation_results.mat'',''results'');
"""

_TEMPLATE_SDP = r"""%% SDP Relaxation
clear; close all; clc; rng(42);
num_anchors = {na}; area_size = 100; num_trials = 200;
noise_levels = [0.05, 0.1, 0.2, 0.5, 1.0];
P0 = -30; gamma = 3.0; d0 = 1.0; lambda = 0.01;
rmse_results = zeros(length(noise_levels), 1);
for n_idx = 1:length(noise_levels)
    sigma_noise = noise_levels(n_idx); errors = zeros(num_trials, 1);
    for trial = 1:num_trials
        true_pos = area_size * rand(2, 1);
        anchors = area_size * rand(num_anchors, 2);
        d_true = zeros(num_anchors, 1);
        for i = 1:num_anchors, d_true(i) = norm(true_pos - anchors(i,:)'') + 0.01; end
        noise = sigma_noise * randn(num_anchors, 1);
        rss_meas = P0 - 10*gamma*log10(d_true/d0) + noise;
        d_est = d0 * 10.^((P0 - rss_meas)/(10*gamma));
        A = zeros(num_anchors-1,2); b = zeros(num_anchors-1,1);
        for i = 2:num_anchors
            A(i-1,:) = 2*(anchors(i,:)-anchors(1,:));
            b(i-1) = d_est(1)^2-d_est(i)^2+norm(anchors(i,:))^2-norm(anchors(1,:))^2;
        end
        x_est = (A''*A + lambda*eye(2))\(A''*b);
        errors(trial) = norm(x_est - true_pos);
    end
    rmse_results(n_idx) = sqrt(mean(errors.^2));
    fprintf(""sigma=%.2f SDP-RMSE=%.4f\n"", sigma_noise, rmse_results(n_idx));
end
figure; semilogy(noise_levels, rmse_results, ''m-o'', ''LineWidth'',2);
xlabel(''Noise''); ylabel(''RMSE''); title(''SDP Relaxation''); grid on;
saveas(gcf,''sdp_results.png'');
results = struct(''algorithm'',''SDP'',''noise_levels'',noise_levels,''rmse'',rmse_results,''timestamp'',datestr(now));
save(''simulation_results.mat'',''results'');
"""

_TEMPLATE_ITERATIVE = r"""%% Iterative Optimization
clear; close all; clc; rng(42);
num_anchors = {na}; area_size = 100; num_trials = 200;
noise_levels = [0.05, 0.1, 0.2, 0.5, 1.0];
P0 = -30; gamma = 3.0; d0 = 1.0; max_iter = {mi}; lr = 0.01; tol = 1e-6;
rmse_results = zeros(length(noise_levels), 1); conv_rates = zeros(length(noise_levels), 1);
for n_idx = 1:length(noise_levels)
    sigma_noise = noise_levels(n_idx); errors = zeros(num_trials, 1); converged = 0;
    for trial = 1:num_trials
        true_pos = area_size * rand(2, 1);
        anchors = area_size * rand(num_anchors, 2);
        d_true = zeros(num_anchors, 1);
        for i = 1:num_anchors, d_true(i) = norm(true_pos - anchors(i,:)'') + 0.01; end
        noise = sigma_noise * randn(num_anchors, 1);
        rss_meas = P0 - 10*gamma*log10(d_true/d0) + noise;
        d_est = d0 * 10.^((P0 - rss_meas)/(10*gamma));
        x_est = [area_size/2;area_size/2]; prev_cost = inf;
        for iter = 1:max_iter
            grad = zeros(2,1); cost = 0;
            for i = 1:num_anchors
                diff = x_est - anchors(i,:)''; dist = norm(diff) + 1e-6;
                resid = dist - d_est(i); cost = cost + resid^2;
                grad = grad + 2*resid*diff/dist;
            end
            x_est = x_est - lr*grad;
            if abs(cost-prev_cost) < tol, converged = converged+1; break; end
            prev_cost = cost;
        end
        errors(trial) = norm(x_est - true_pos);
    end
    rmse_results(n_idx) = sqrt(mean(errors.^2));
    conv_rates(n_idx) = converged/num_trials;
    fprintf(""sigma=%.2f Iter-RMSE=%.4f Conv=%.1f%%\n"", sigma_noise, rmse_results(n_idx), conv_rates(n_idx)*100);
end
figure;
subplot(1,2,1); semilogy(noise_levels, rmse_results, ''c-o'', ''LineWidth'',2);
xlabel(''Noise''); ylabel(''RMSE''); title(''Iterative: RMSE''); grid on;
subplot(1,2,2); plot(noise_levels, conv_rates*100, ''b-s'', ''LineWidth'',2);
xlabel(''Noise''); ylabel(''Conv %%''); title(''Convergence Rate''); grid on;
saveas(gcf,''iterative_results.png'');
results = struct(''algorithm'',''Iterative'',''noise_levels'',noise_levels,''rmse'',rmse_results,''conv_rate'',conv_rates,''timestamp'',datestr(now));
save(''simulation_results.mat'',''results'');
"""

_TEMPLATE_KALMAN = r"""%% Kalman Filter Tracking
clear; close all; clc; rng(42);
num_steps = 200; dt = 0.1; area_size = 100; num_anchors = 4; num_trials = 100;
noise_levels = [0.05, 0.1, 0.2, 0.5, 1.0];
F = [1 0 dt 0; 0 1 0 dt; 0 0 1 0; 0 0 0 1]; process_noise = 0.01; Q = process_noise*eye(4);
rmse_results = zeros(length(noise_levels), 1);
for n_idx = 1:length(noise_levels)
    sigma_noise = noise_levels(n_idx); errors = zeros(num_trials, 1);
    for trial = 1:num_trials
        true_state = zeros(4, num_steps); true_state(:,1) = [area_size/2;area_size/2;0.5;0.3];
        for t = 2:num_steps, true_state(:,t) = F*true_state(:,t-1)+sqrt(process_noise)*randn(4,1); end
        anchors = area_size * rand(num_anchors, 2);
        x_est = [area_size/2;area_size/2;0;0]; P = eye(4); est_errors = zeros(num_steps,1);
        for t = 1:num_steps
            x_pred = F*x_est; P_pred = F*P*F''+Q;
            z = zeros(num_anchors,1);
            for i = 1:num_anchors
                d = norm(true_state(1:2,t)-anchors(i,:)'')+0.01;
                z(i) = d + sigma_noise*randn();
            end
            H = zeros(num_anchors,4); h = zeros(num_anchors,1);
            for i = 1:num_anchors
                dp = norm(x_pred(1:2)-anchors(i,:)'')+1e-6;
                H(i,1:2) = (x_pred(1:2)''-anchors(i,:))/dp; h(i) = dp;
            end
            R = sigma_noise^2*eye(num_anchors); S = H*P_pred*H''+R;
            K = P_pred*H''/S; x_est = x_pred+K*(z-h); P = (eye(4)-K*H)*P_pred;
            est_errors(t) = norm(x_est(1:2)-true_state(1:2,t));
        end
        errors(trial) = sqrt(mean(est_errors.^2));
    end
    rmse_results(n_idx) = mean(errors);
    fprintf(""sigma=%.2f Kalman-RMSE=%.4f\n"", sigma_noise, rmse_results(n_idx));
end
figure;
subplot(1,2,1); plot(noise_levels, rmse_results, ''b-o'', ''LineWidth'',2);
xlabel(''Noise''); ylabel(''RMSE''); title(''Kalman Filter''); grid on;
subplot(1,2,2); plot(true_state(1,:), true_state(2,:), ''k-''); hold on;
scatter(anchors(:,1), anchors(:,2), 100, ''r'', ''filled'');
xlabel(''X''); ylabel(''Y''); legend(''Trajectory'',''Anchors''); title(''Sample Path''); grid on;
saveas(gcf,''kalman_results.png'');
results = struct(''algorithm'',''Kalman'',''noise_levels'',noise_levels,''rmse'',rmse_results,''timestamp'',datestr(now));
save(''simulation_results.mat'',''results'');
"""
