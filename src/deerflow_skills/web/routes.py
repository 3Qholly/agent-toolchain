"""
API routes for DeerFlow Web Application.
"""

import os
import uuid
import traceback
from datetime import datetime
from pathlib import Path

from flask import Blueprint, request, jsonify, send_from_directory, render_template, current_app, Response, stream_with_context

from ..registry import SkillRegistry
from ..schemas import SkillConfig, extract_json, get_session_output_dir
from ..agent import IntentParser

bp = Blueprint("main", __name__)

_registry = SkillRegistry()
_parser = IntentParser()


def _save_upload(file) -> str:
    """Save uploaded file and return its path."""
    filename = f"{uuid.uuid4().hex[:8]}_{file.filename}"
    path = Path(current_app.config["UPLOAD_FOLDER"]) / filename
    file.save(str(path))
    return str(path)


def _run_skill(skill_name: str, input_path: str, params: dict, timeout: int = 300) -> dict:
    """Execute a skill and return JSON-serializable result."""
    import shutil
    skill = _registry.load(skill_name)
    # Extract output_path from params into SkillConfig
    output_path = params.pop("output_path", None)
    config = SkillConfig(skill_name=skill_name, input_path=input_path, output_path=output_path, params=params, timeout=timeout)
    result = skill.execute(config)
    upload_dir = Path(current_app.config["UPLOAD_FOLDER"])
    served_artifacts = []
    for artifact_path in result.artifacts:
        src = Path(artifact_path)
        if src.exists():
            dst = upload_dir / src.name
            if src.resolve() != dst.resolve():
                shutil.copy2(str(src), str(dst))
            served_artifacts.append(str(dst))
        else:
            served_artifacts.append(artifact_path)
    return {
        "success": result.success,
        "summary": result.summary,
        "output_path": result.output_path,
        "metrics": result.metrics,
        "errors": result.errors,
        "artifacts": served_artifacts,
    }


def _relative_artifacts(artifacts: list[str]) -> list[str]:
    upload_dir = Path(current_app.config["UPLOAD_FOLDER"])
    urls = []
    for a in artifacts:
        p = Path(a)
        try:
            rel = p.relative_to(upload_dir)
            urls.append(f"/uploads/{rel}")
        except ValueError:
            urls.append(f"/uploads/{p.name}")
    return urls


# --- SSE progress support ---
import threading
import queue as queue_mod
import time as _time

_progress_queues: dict[str, queue_mod.Queue] = {}


def _emit_progress(task_id: str, event: str, data: dict):
    """Push a progress event to all listeners of a task."""
    if task_id in _progress_queues:
        _progress_queues[task_id].put((event, data))


def _run_skill_with_progress(task_id: str, skill_name: str, input_path: str, params: dict, timeout: int = 300):
    """Execute a skill in background, emitting SSE progress events."""
    _emit_progress(task_id, "step_start", {"skill": skill_name})
    try:
        result = _run_skill(skill_name, input_path, params, timeout=timeout)
        _emit_progress(task_id, "step_done", {"skill": skill_name, "success": result["success"], "summary": result["summary"]})
        return result
    except Exception as e:
        _emit_progress(task_id, "step_error", {"skill": skill_name, "error": str(e)})
        raise


def _resolve_open_path(path: str) -> Path:
    """Resolve a UI path or /uploads URL to a local path."""
    if path.startswith("/uploads/"):
        rel = path[len("/uploads/"):].replace("/", os.sep)
        return Path(current_app.config["UPLOAD_FOLDER"]) / rel
    return Path(path)


def _try_llm_interpret(message: str):
    """Try using LLM to interpret the user message into a skill call."""
    try:
        from deerflow_skills.llm_interface import get_llm
        llm = get_llm()
        if not llm.is_available:
            return None
        skills_info = chr(10).join(
            f"- {s['name']}: {s['description']}"
            for s in _registry.list_skills()
        )
        prompt = f"""Available skills:
{skills_info}

User message: {message}

If the message matches a skill, output JSON: {{"skill": "<skill_name>", "reply": "<brief Chinese reply>"}}
If no match, output JSON: {{"skill": null, "reply": "<helpful Chinese reply suggesting what they can do>"}}
Output ONLY JSON."""
        resp = llm.chat("You are a helpful assistant. Output ONLY JSON.", prompt, max_tokens=300)
        data = extract_json(resp.content, expect="object")
        if data.get("skill"):
            return None
        return {
            "success": True,
            "summary": data.get("reply", "你好！请告诉我你想做什么。"),
            "artifacts": [],
        }
    except Exception:
        return None


# Pages

@bp.route("/")
def index():
    return render_template("index.html")


@bp.route("/uploads/<path:filename>")
def serve_upload(filename):
    return send_from_directory(current_app.config["UPLOAD_FOLDER"], filename)


# API: Skills list

@bp.route("/api/skills")
def list_skills():
    return jsonify(_registry.list_skills())


# API: Paper Review

@bp.route("/api/review", methods=["POST"])
def review():
    file = request.files.get("file")
    if not file:
        return jsonify({"success": False, "errors": ["No file uploaded"]}), 400
    input_path = _save_upload(file)
    standard = request.form.get("review_standard", "ieee")
    try:
        result = _run_skill("academic_paper_review", input_path, {"review_standard": standard})
        result["artifacts"] = _relative_artifacts(result["artifacts"])
        return jsonify(result)
    except Exception as e:
        return jsonify({"success": False, "errors": [str(e), traceback.format_exc()]}), 500


# API: Algorithm Extraction

@bp.route("/api/extract-algorithm", methods=["POST"])
def extract_algorithm():
    file = request.files.get("file")
    if not file:
        return jsonify({"success": False, "errors": ["No file uploaded"]}), 400
    input_path = _save_upload(file)
    try:
        result = _run_skill("algorithm_extraction", input_path, {})
        result["artifacts"] = _relative_artifacts(result["artifacts"])
        return jsonify(result)
    except Exception as e:
        return jsonify({"success": False, "errors": [str(e), traceback.format_exc()]}), 500


# API: Run MATLAB

@bp.route("/api/run-matlab", methods=["POST"])
def run_matlab():
    file = request.files.get("file")
    if file:
        input_path = _save_upload(file)
    else:
        input_path = request.form.get("input_path", "")
    timeout = int(request.form.get("timeout", 300))
    try:
        result = _run_skill("matlab_runner", input_path, {"timeout": timeout})
        result["artifacts"] = _relative_artifacts(result["artifacts"])
        return jsonify(result)
    except Exception as e:
        return jsonify({"success": False, "errors": [str(e), traceback.format_exc()]}), 500


# API: Analyze Simulation

@bp.route("/api/analyze-simulation", methods=["POST"])
def analyze_simulation():
    file = request.files.get("file")
    if file:
        input_path = _save_upload(file)
    else:
        input_path = request.form.get("input_path", "")
    threshold = float(request.form.get("threshold", 3.0))
    try:
        result = _run_skill("simulation_analysis", input_path, {"threshold": threshold})
        result["artifacts"] = _relative_artifacts(result["artifacts"])
        return jsonify(result)
    except Exception as e:
        return jsonify({"success": False, "errors": [str(e), traceback.format_exc()]}), 500


# API: Charts

@bp.route("/api/chart", methods=["POST"])
def chart():
    file = request.files.get("file")
    chart_type = request.form.get("chart_type", "cdf")
    if file:
        input_path = _save_upload(file)
    else:
        input_path = ""
    try:
        result = _run_skill("chart_visualization", input_path, {"chart_type": chart_type})
        result["artifacts"] = _relative_artifacts(result["artifacts"])
        return jsonify(result)
    except Exception as e:
        return jsonify({"success": False, "errors": [str(e), traceback.format_exc()]}), 500


# API: Data Analysis

@bp.route("/api/analysis", methods=["POST"])
def analysis():
    file = request.files.get("file")
    if file:
        input_path = _save_upload(file)
    else:
        input_path = request.form.get("input_path", "")
    try:
        result = _run_skill("data_analysis", input_path, {})
        result["artifacts"] = _relative_artifacts(result["artifacts"])
        return jsonify(result)
    except Exception as e:
        return jsonify({"success": False, "errors": [str(e), traceback.format_exc()]}), 500


# API: Code Documentation

@bp.route("/api/docs", methods=["POST"])
def docs():
    file = request.files.get("file")
    dir_path = request.form.get("dir_path", "")
    if file:
        input_path = _save_upload(file)
    elif dir_path:
        input_path = dir_path
    else:
        return jsonify({"success": False, "errors": ["请提供源代码文件或目录路径"]}), 400
    doc_format = request.form.get("format", "markdown")
    try:
        result = _run_skill("code_documentation", input_path, {"format": doc_format})
        result["artifacts"] = _relative_artifacts(result["artifacts"])
        return jsonify(result)
    except Exception as e:
        return jsonify({"success": False, "errors": [str(e), traceback.format_exc()]}), 500


# API: Research

@bp.route("/api/research", methods=["POST"])
def research():
    data = request.get_json(silent=True) or {}
    query = data.get("query", "").strip()
    if not query:
        return jsonify({"success": False, "errors": ["研究主题不能为空"]}), 400
    own_algorithm = data.get("own_algorithm", "")
    params = {"query": query, "include_comparison": bool(own_algorithm)}
    if own_algorithm:
        params["own_algorithm"] = own_algorithm
    try:
        result = _run_skill("deep_research", "", params)
        result["artifacts"] = _relative_artifacts(result["artifacts"])
        return jsonify(result)
    except Exception as e:
        return jsonify({"success": False, "errors": [str(e), traceback.format_exc()]}), 500


# API: Generate Report

@bp.route("/api/generate-report", methods=["POST"])
def generate_report():
    data = request.get_json(silent=True) or {}
    title = data.get("title", "WSN定位算法研究报告")
    sections = data.get("sections", None)
    file = request.files.get("file")
    if file:
        input_path = _save_upload(file)
    else:
        input_path = data.get("input_path", "")
    params = {"title": title}
    if sections:
        params["sections"] = sections
    try:
        result = _run_skill("word_report", input_path, params)
        result["artifacts"] = _relative_artifacts(result["artifacts"])
        return jsonify(result)
    except Exception as e:
        return jsonify({"success": False, "errors": [str(e), traceback.format_exc()]}), 500



# API: Algorithm Verification (Full Pipeline)

@bp.route("/api/verify", methods=["POST"])
def verify():
    file = request.files.get("file")
    if not file:
        return jsonify({"success": False, "errors": ["No file uploaded"]}), 400
    input_path = _save_upload(file)
    # Create per-session output directory under outputs/
    session_dir = get_session_output_dir("verify")
    project_dir = str(session_dir)
    timeout = int(request.form.get("timeout", 600))
    threshold = float(request.form.get("threshold", 3.0))
    localization_task = request.form.get("localization_task", "auto")
    measurement_model = request.form.get("measurement_model", "auto")
    matlab_path = request.form.get("matlab_path", "").strip()
    params = {
        "project_dir": project_dir,
        "threshold": threshold,
        "localization_task": localization_task,
        "measurement_model": measurement_model,
        "allow_python_fallback": True,
    }
    if matlab_path:
        params["matlab_path"] = matlab_path
    try:
        result = _run_skill("algorithm_verification", input_path, params, timeout=timeout)
        result["artifacts"] = _relative_artifacts(result["artifacts"])
        return jsonify(result)
    except Exception as e:
        return jsonify({"success": False, "errors": [str(e), traceback.format_exc()]}), 500

# API: AI Agent (Natural Language)



# API: Open file/folder in OS

@bp.route("/api/progress/<task_id>")
def sse_progress(task_id):
    """SSE endpoint for real-time progress updates."""
    def generate():
        q = queue_mod.Queue()
        _progress_queues[task_id] = q
        try:
            while True:
                try:
                    event, data = q.get(timeout=30)
                    import json as _json
                    yield f"event: {event}\ndata: {_json.dumps(data, ensure_ascii=False)}\n\n"
                    if event in ("done", "error"):
                        break
                except queue_mod.Empty:
                    yield ": keepalive\n\n"
        finally:
            _progress_queues.pop(task_id, None)

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@bp.route("/api/open-file")
def open_file():
    """Open a file with the OS default handler."""
    path = request.args.get("path", "")
    if not path:
        return jsonify({"success": False, "errors": ["No path"]}), 400
    p = _resolve_open_path(path)
    if not p.exists():
        return jsonify({"success": False, "errors": ["File not found"]}), 404
    # Only allow paths under project root
    root = Path(__file__).resolve().parents[3]
    try:
        p.resolve().relative_to(root.resolve())
    except ValueError:
        return jsonify({"success": False, "errors": ["Access denied"]}), 403
    try:
        import subprocess, sys
        if sys.platform == "win32":
            try:
                os.startfile(str(p))
            except OSError:
                subprocess.Popen(["explorer.exe", "/select,", str(p)])
        elif sys.platform == "darwin":
            subprocess.run(["open", str(p)])
        else:
            subprocess.run(["xdg-open", str(p)])
        return jsonify({"success": True, "summary": "Opened: " + p.name})
    except Exception as e:
        return jsonify({"success": False, "errors": [str(e)]}), 500


@bp.route("/api/open-folder")
def open_folder():
    """Open a folder in the OS file explorer."""
    path = request.args.get("path", "")
    if not path:
        return jsonify({"success": False, "errors": ["No path"]}), 400
    p = _resolve_open_path(path)
    if not p.exists():
        return jsonify({"success": False, "errors": ["Folder not found"]}), 404
    root = Path(__file__).resolve().parents[3]
    try:
        p.resolve().relative_to(root.resolve())
    except ValueError:
        return jsonify({"success": False, "errors": ["Access denied"]}), 403
    try:
        import subprocess, sys
        if sys.platform == "win32":
            subprocess.Popen(["explorer.exe", str(p)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p)])
        return jsonify({"success": True, "summary": "Opened folder: " + str(p)})
    except Exception as e:
        return jsonify({"success": False, "errors": [str(e)]}), 500


@bp.route("/api/llm-status")
def llm_status():
    """Check LLM API configuration status."""
    from ..llm_interface import LLMInterface
    llm = LLMInterface.get_instance()
    return jsonify({
        "success": True,
        "available": llm.is_available,
        "model": llm.model,
    })


@bp.route("/api/llm-config", methods=["POST"])
def llm_config():
    """Update LLM API key at runtime."""
    data = request.get_json(silent=True) or {}
    api_key = data.get("api_key", "").strip()
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
    model = data.get("model", "").strip()
    from ..llm_interface import LLMInterface
    LLMInterface.reset_instance()
    llm = LLMInterface.get_instance(model or "auto")
    return jsonify({
        "success": True,
        "available": llm.is_available,
        "model": llm.model,
    })


@bp.route("/api/list-folder")
def list_folder():
    """Return a safe listing for a generated local folder."""
    path = request.args.get("path", "")
    if not path:
        return jsonify({"success": False, "errors": ["No path"]}), 400
    p = _resolve_open_path(path)
    if not p.exists():
        return jsonify({"success": False, "errors": ["Folder not found"]}), 404
    if p.is_file():
        p = p.parent

    root = Path(__file__).resolve().parents[3]
    try:
        p.resolve().relative_to(root.resolve())
    except ValueError:
        return jsonify({"success": False, "errors": ["Access denied"]}), 403

    upload_dir = Path(current_app.config["UPLOAD_FOLDER"]).resolve()
    items = []
    for child in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
        item = {
            "name": child.name,
            "path": str(child),
            "is_dir": child.is_dir(),
            "size": child.stat().st_size if child.is_file() else None,
            "url": None,
        }
        if child.is_file():
            try:
                rel = child.resolve().relative_to(upload_dir)
                item["url"] = "/uploads/" + rel.as_posix()
            except ValueError:
                item["url"] = None
        items.append(item)

    return jsonify({"success": True, "path": str(p), "items": items})

@bp.route("/api/agent", methods=["POST"])
def agent():
    """Natural language agent with LLM multi-step support."""
    if request.content_type and "multipart" in request.content_type:
        message = request.form.get("message", "").strip()
        file = request.files.get("file")
    else:
        data = request.get_json(silent=True) or {}
        message = data.get("message", "").strip()
        file = None

    if not message:
        return jsonify({"success": False, "errors": ["Message required"]}), 400

    # Handle greetings
    greeting_words = {"hello", "hi", "hey", "help"}
    msg_lower = message.lower().strip().rstrip("?!")
    if msg_lower in greeting_words:
        skills_list = chr(10).join(
            "- **{}**: {}".format(s["name"], s["description"])
            for s in _registry.list_skills()
        )
        return jsonify({
            "success": True,
            "summary": (
                "Hello! I am DeerFlow AI Agent. I can help with:\n\n"
                + skills_list
                + "\n\nTell me what you need. Multi-step OK: review+verify, extract+run+analyze."
            ),
            "artifacts": [],
        })

    # Multi-step intent parsing (LLM-first, keyword-fallback)
    steps = _parser.parse_multi(message)
    if not steps:
        llm_hint = _try_llm_interpret(message)
        if llm_hint:
            return jsonify(llm_hint)
        skills_list = chr(10).join(
            "- **{}**: {}".format(s["name"], s["description"])
            for s in _registry.list_skills()
        )
        return jsonify({
            "success": False,
            "errors": ["Cannot understand your request"],
            "hint": "Try: review paper, extract algorithm, verify, chart, analyze, research, report.\n\nSkills:\n" + skills_list
        })

    # Save uploaded file
    uploaded_path = ""
    if file:
        uploaded_path = _save_upload(file)

    # Generate task ID for SSE progress
    task_id = uuid.uuid4().hex[:8]

    # Create per-session output directory under outputs/
    session_dir = get_session_output_dir("agent", session_id=task_id)

    # Execute all steps in sequence with output chaining
    all_results = []
    combined_artifacts = []
    combined_metrics = {}
    combined_errors = []
    shared_input = uploaded_path
    last_output_path = ""
    last_extraction_artifacts = []  # .m files from extraction step
    last_verify_dir = ""           # output dir from verification step

    for i, step in enumerate(steps):
        skill_name = step["skill"]
        params = step.get("params", {})

        input_path = ""
        if step.get("needs_file", True):
            input_path = shared_input or params.pop("input_path", "")
            if not input_path:
                combined_errors.append(
                    "Step {} ({}): No file provided. Please upload a paper.".format(i + 1, skill_name)
                )
                all_results.append({
                    "step": i + 1, "skill": skill_name,
                    "description": step.get("description", skill_name),
                    "success": False,
                    "summary": "No file - please upload a paper/document file",
                })
                _emit_progress(task_id, "step_error", {"step": i+1, "skill": skill_name, "error": "No file"})
                continue

        # Skill-specific defaults — all skills save to the session directory
        if skill_name == "deep_research":
            params.setdefault("query", message)
            params.setdefault("include_comparison", False)
            params.setdefault("output_path", str(session_dir))
        elif skill_name == "word_report":
            params.setdefault("title", "Research Report")
            params.setdefault("output_path", str(session_dir))
        elif skill_name == "algorithm_verification":
            params.setdefault("project_dir", str(session_dir))
            # Chain: pass .m files from extraction step so verification reuses them
            if last_extraction_artifacts:
                params["matlab_files"] = ";".join(last_extraction_artifacts)
                params["allow_python_fallback"] = True
        elif skill_name == "algorithm_extraction":
            params.setdefault("output_path", str(session_dir))
        elif skill_name == "simulation_analysis":
            params.setdefault("output_path", str(session_dir))
            # Chain: use verification output dir as input
            if last_verify_dir:
                input_path = last_verify_dir
        elif skill_name == "data_analysis":
            params.setdefault("output_path", str(session_dir))
        elif skill_name == "chart_visualization":
            params.setdefault("output_path", str(session_dir))
        elif skill_name == "code_documentation":
            params.setdefault("output_path", str(session_dir))

        _emit_progress(task_id, "step_start", {"step": i+1, "skill": skill_name, "total": len(steps)})
        try:
            result = _run_skill(skill_name, input_path, params)
            all_results.append({
                "step": i + 1,
                "skill": skill_name,
                "description": step.get("description", skill_name),
                "success": result["success"],
                "summary": result["summary"],
            })
            if result.get("artifacts"):
                combined_artifacts.extend(result["artifacts"])
            if result.get("metrics"):
                combined_metrics.update(result["metrics"])
            if result.get("errors"):
                combined_errors.extend(result["errors"])

            _emit_progress(task_id, "step_done", {"step": i+1, "skill": skill_name, "success": result["success"]})

            # Chain outputs to next step
            if result["success"]:
                # extraction -> verification: collect .m files
                if skill_name == "algorithm_extraction":
                    last_extraction_artifacts = [
                        a for a in result.get("artifacts", []) if a.endswith(".m")
                    ]
                # verification -> analysis: collect output dir
                elif skill_name == "algorithm_verification":
                    last_verify_dir = result.get("output_path", "")
                    last_output_path = last_verify_dir
        except Exception as e:
            combined_errors.append("Step {} ({}): {}".format(i + 1, skill_name, e))
            all_results.append({
                "step": i + 1,
                "skill": skill_name,
                "description": step.get("description", skill_name),
                "success": False,
                "summary": str(e),
            })
            _emit_progress(task_id, "step_error", {"step": i+1, "skill": skill_name, "error": str(e)})

    _emit_progress(task_id, "done", {"total_steps": len(steps)})

    # Build combined response
    summary_parts = []
    for r in all_results:
        status = "OK" if r["success"] else "FAIL"
        summary_parts.append("[{}] {}".format(status, r["description"]))

    combined_artifacts = _relative_artifacts(combined_artifacts)

    return jsonify({
        "success": len(combined_errors) == 0,
        "summary": " | ".join(summary_parts) if summary_parts else "No steps executed",
        "output_path": last_output_path or uploaded_path,
        "steps": all_results,
        "metrics": combined_metrics,
        "errors": combined_errors,
        "artifacts": combined_artifacts,
        "task_id": task_id,
    })
