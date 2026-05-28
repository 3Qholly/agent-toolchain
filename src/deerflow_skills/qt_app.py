"""Qt desktop application for the DeerFlow communication skill toolchain."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import threading
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


try:  # PySide6 first: it is the official Qt for Python binding.
    from PySide6.QtCore import Qt, QThread, QTimer, Signal, QUrl
    from PySide6.QtGui import QAction, QDesktopServices
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QDialog,
        QDialogButtonBox,
        QFileDialog,
        QFormLayout,
        QFrame,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QListWidget,
        QListWidgetItem,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QPlainTextEdit,
        QSplitter,
        QTableWidget,
        QTableWidgetItem,
        QTabWidget,
        QTextEdit,
        QVBoxLayout,
        QWidget,
    )
except ImportError:
    try:
        from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal as Signal, QUrl
        from PyQt6.QtGui import QAction, QDesktopServices
        from PyQt6.QtWidgets import (
            QApplication,
            QCheckBox,
            QComboBox,
            QDialog,
            QDialogButtonBox,
            QFileDialog,
            QFormLayout,
            QFrame,
            QHBoxLayout,
            QLabel,
            QLineEdit,
            QListWidget,
            QListWidgetItem,
            QMainWindow,
            QMessageBox,
            QPushButton,
            QPlainTextEdit,
            QSplitter,
            QTableWidget,
            QTableWidgetItem,
            QTabWidget,
            QTextEdit,
            QVBoxLayout,
            QWidget,
        )
    except ImportError:
        try:
            from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal as Signal, QUrl
            from PyQt5.QtGui import QDesktopServices
            from PyQt5.QtWidgets import (
                QAction,
                QApplication,
                QCheckBox,
                QComboBox,
                QDialog,
                QDialogButtonBox,
                QFileDialog,
                QFormLayout,
                QFrame,
                QHBoxLayout,
                QLabel,
                QLineEdit,
                QListWidget,
                QListWidgetItem,
                QMainWindow,
                QMessageBox,
                QPushButton,
                QPlainTextEdit,
                QSplitter,
                QTableWidget,
                QTableWidgetItem,
                QTabWidget,
                QTextEdit,
                QVBoxLayout,
                QWidget,
            )
        except ImportError as exc:
            raise SystemExit(
                "未检测到 Qt Python 绑定。请先安装其中一种：\n"
                "  pip install PySide6\n"
                "或：pip install PyQt6\n"
                "或：pip install PyQt5"
            ) from exc

from deerflow_skills.registry import SkillRegistry
from deerflow_skills.schemas import SkillConfig, SkillResult
from deerflow_skills.llm_interface import LLMInterface, get_llm
from deerflow_skills.agent import IntentParser


USER_ROLE = getattr(getattr(Qt, "ItemDataRole", Qt), "UserRole")
HORIZONTAL = getattr(getattr(Qt, "Orientation", Qt), "Horizontal")
PASSWORD_ECHO = getattr(getattr(QLineEdit, "EchoMode", QLineEdit), "Password")
MESSAGEBOX_BUTTON = getattr(QMessageBox, "StandardButton", QMessageBox)
YES_BUTTON = getattr(MESSAGEBOX_BUTTON, "Yes")
NO_BUTTON = getattr(MESSAGEBOX_BUTTON, "No")

LLM_REQUIRED_SKILLS = {
    "academic_paper_review",
    "algorithm_extraction",
    "algorithm_verification",
    "deep_research",
}

AGENT_FILE_HINTS = {
    "academic_paper_review": [".pdf", ".tex", ".md", ".txt"],
    "algorithm_extraction": [".pdf", ".tex", ".md", ".txt"],
    "algorithm_verification": [".pdf", ".tex", ".md", ".txt"],
    "matlab_runner": [".m"],
    "simulation_analysis": [".mat", ".npz", ".npy", ".csv", ".json"],
    "chart_visualization": [".mat", ".npz", ".npy", ".csv", ".json"],
    "data_analysis": [".mat", ".npz", ".npy", ".csv", ".json"],
    "code_documentation": [".m", ".py"],
    "word_report": [".md", ".txt", ".json", ".docx"],
}


def runtime_env_path() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / ".env"
    return Path(__file__).resolve().parents[2] / ".env"


def _read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _write_env_values(path: Path, updates: dict[str, str]) -> None:
    existing = _read_env_file(path)
    existing.update({k: v for k, v in updates.items() if v})
    lines = [f"{key}={value}" for key, value in existing.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for key, value in updates.items():
        if value:
            os.environ[key] = value
    LLMInterface.reset_instance()


def has_llm_api_key() -> bool:
    return get_llm().is_available


def exec_dialog(dialog: QDialog) -> int:
    if hasattr(dialog, "exec"):
        return dialog.exec()
    return dialog.exec_()


@dataclass
class FieldSpec:
    key: str
    label: str
    kind: str = "text"
    default: Any = ""
    placeholder: str = ""
    options: list[tuple[str, str]] = field(default_factory=list)
    mode: str = "file"
    filters: str = "All Files (*)"
    required: bool = False
    role: str = "param"


@dataclass
class TaskSpec:
    title: str
    skill_name: str
    description: str
    fields: list[FieldSpec]


TASKS: list[TaskSpec] = [
    TaskSpec(
        "论文审阅",
        "academic_paper_review",
        "读取论文并生成结构化审稿意见、贡献分析与改进建议。",
        [
            FieldSpec("input_path", "论文文件", "path", required=True, role="input", filters="Documents (*.pdf *.tex *.md *.txt);;All Files (*)"),
            FieldSpec("review_standard", "审阅标准", "combo", "ieee", options=[("ieee", "IEEE"), ("acm", "ACM"), ("springer", "Springer"), ("general", "通用")]),
            FieldSpec("output_path", "输出路径", "path", mode="save", role="output", filters="Markdown (*.md);;Text (*.txt);;All Files (*)"),
        ],
    ),
    TaskSpec(
        "算法提取",
        "algorithm_extraction",
        "从论文中提取定位算法，生成 MATLAB 代码并检查与论文描述的一致性。",
        [
            FieldSpec("input_path", "论文文件", "path", required=True, role="input", filters="Documents (*.pdf *.tex *.md *.txt);;All Files (*)"),
            FieldSpec("output_path", "输出目录", "path", mode="directory", role="output"),
        ],
    ),
    TaskSpec(
        "算法复现验证",
        "algorithm_verification",
        "论文读取、算法理解、MATLAB 生成、仿真运行、指标分析与报告生成的一站式流程。",
        [
            FieldSpec("input_path", "论文文件", "path", required=True, role="input", filters="Documents (*.pdf *.tex *.md *.txt);;All Files (*)"),
            FieldSpec("project_dir", "项目文件夹", "text", "paper_verify", placeholder="例如 toa_nlos_2026_verify"),
            FieldSpec("localization_task", "定位任务", "combo", "auto", options=[("auto", "自动识别"), ("source_localization", "源/目标定位"), ("node_localization", "节点定位"), ("cooperative_localization", "协作定位"), ("tracking", "动态跟踪"), ("nlos_robust", "NLOS/鲁棒定位"), ("joint_parameter_localization", "位置与信道参数联合估计")]),
            FieldSpec("measurement_model", "测量模型", "combo", "auto", options=[("auto", "自动识别"), ("rss", "RSS"), ("toa", "TOA"), ("tdoa", "TDOA"), ("aoa", "AOA"), ("hybrid", "混合")]),
            FieldSpec("threshold", "正确阈值(m)", "text", "3.0"),
            FieldSpec("timeout", "超时(秒)", "text", "600", role="timeout"),
            FieldSpec("matlab_path", "MATLAB 路径", "path", mode="file", filters="Executables (*.exe);;All Files (*)"),
        ],
    ),
    TaskSpec(
        "运行 MATLAB",
        "matlab_runner",
        "运行 MATLAB 脚本并收集仿真输出。",
        [
            FieldSpec("input_path", "MATLAB 文件", "path", required=True, role="input", filters="MATLAB (*.m);;All Files (*)"),
            FieldSpec("timeout", "超时(秒)", "text", "300", role="timeout"),
            FieldSpec("output_path", "输出目录", "path", mode="directory", role="output"),
        ],
    ),
    TaskSpec(
        "仿真结果分析",
        "simulation_analysis",
        "分析 .mat/.npz 等仿真结果，计算 RMSE、准确率、召回率等指标。",
        [
            FieldSpec("input_path", "结果文件", "path", required=True, role="input", filters="Data (*.mat *.npz *.npy *.csv *.json);;All Files (*)"),
            FieldSpec("threshold", "正确阈值(m)", "text", "3.0"),
            FieldSpec("output_path", "输出路径", "path", mode="save", role="output", filters="Markdown (*.md);;All Files (*)"),
        ],
    ),
    TaskSpec(
        "图表生成",
        "chart_visualization",
        "从仿真数据生成 CDF、RMSE、热力图、箱线图等论文级图表；不选数据时会使用演示数据。",
        [
            FieldSpec("input_path", "数据文件", "path", role="input", filters="Data (*.mat *.npz *.npy *.csv *.json);;All Files (*)"),
            FieldSpec("chart_type", "图表类型", "combo", "cdf", options=[("cdf", "CDF"), ("rmse_vs_snr", "RMSE vs SNR"), ("heatmap", "热力图"), ("boxplot", "箱线图"), ("bar", "柱状图"), ("line", "折线图"), ("scatter", "散点图")]),
            FieldSpec("output_path", "输出路径", "path", mode="save", role="output", filters="PNG (*.png);;PDF (*.pdf);;All Files (*)"),
        ],
    ),
    TaskSpec(
        "数据分析",
        "data_analysis",
        "对传感器或仿真数据做统计摘要、异常检测和相关性分析。",
        [
            FieldSpec("input_path", "数据文件", "path", required=True, role="input", filters="Data (*.mat *.npz *.npy *.csv *.json);;All Files (*)"),
            FieldSpec("output_path", "输出路径", "path", mode="save", role="output", filters="Markdown (*.md);;All Files (*)"),
        ],
    ),
    TaskSpec(
        "代码文档",
        "code_documentation",
        "为 MATLAB/Python 源码生成 Markdown、LaTeX、HTML 或 RST 文档。",
        [
            FieldSpec("input_path", "源码文件/目录", "path", required=True, role="input", mode="any", filters="Code (*.m *.py *.txt);;All Files (*)"),
            FieldSpec("format", "输出格式", "combo", "markdown", options=[("markdown", "Markdown"), ("latex", "LaTeX"), ("html", "HTML"), ("rst", "RST")]),
            FieldSpec("output_path", "输出路径", "path", mode="save", role="output", filters="All Files (*)"),
        ],
    ),
    TaskSpec(
        "深度研究",
        "deep_research",
        "围绕研究主题做文献综述、算法对比和研究空白分析。",
        [
            FieldSpec("query", "研究主题", "multiline", required=True, placeholder="例如 RSS-based cooperative localization in WSN"),
            FieldSpec("own_algorithm", "自有算法名", "text", placeholder="可选，用于对比分析"),
            FieldSpec("include_comparison", "包含对比分析", "checkbox", True),
            FieldSpec("output_path", "输出路径", "path", mode="save", role="output", filters="Markdown (*.md);;All Files (*)"),
        ],
    ),
    TaskSpec(
        "Word 报告",
        "word_report",
        "把审阅、算法、仿真与研究结果整理成 Word 报告。",
        [
            FieldSpec("input_path", "结果文件/目录", "path", mode="any", role="input"),
            FieldSpec("title", "报告标题", "text", "Research Report"),
            FieldSpec("aggregate", "自动聚合目录结果", "checkbox", True),
            FieldSpec("output_path", "输出路径", "path", mode="save", role="output", filters="Word (*.docx);;All Files (*)"),
        ],
    ),
]


class ApiKeyDialog(QDialog):
    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("配置 API Key")
        self.setMinimumWidth(560)
        self.providers = LLMInterface.provider_options()

        self.provider_combo = QComboBox()
        for provider in self.providers:
            self.provider_combo.addItem(provider["label"], provider["name"])

        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(PASSWORD_ECHO)
        self.key_edit.setPlaceholderText("粘贴 API Key")

        self.model_edit = QLineEdit()
        self.base_url_edit = QLineEdit()

        self.env_path_label = QLabel(str(runtime_env_path()))
        self.env_path_label.setWordWrap(True)

        intro = QLabel(
            "未检测到可用 API Key。请添加一个 OpenAI-Compatible 接口的 Key；"
            "常见平台如 OpenAI、DeepSeek、通义千问、智谱、Kimi、硅基流动、"
            "OpenRouter、Groq、Gemini 兼容接口等都支持。"
        )
        intro.setWordWrap(True)

        form = QFormLayout()
        form.addRow("供应商", self.provider_combo)
        form.addRow("API Key", self.key_edit)
        form.addRow("模型名称", self.model_edit)
        form.addRow("Base URL", self.base_url_edit)
        form.addRow("保存位置", self.env_path_label)

        buttons = QDialogButtonBox()
        button_role = getattr(QDialogButtonBox, "ButtonRole", QDialogButtonBox)
        ok_button = buttons.addButton("保存", getattr(button_role, "AcceptRole"))
        cancel_button = buttons.addButton("稍后再说", getattr(button_role, "RejectRole"))
        ok_button.clicked.connect(self.accept)
        cancel_button.clicked.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addLayout(form)
        layout.addWidget(buttons)

        self.provider_combo.currentIndexChanged.connect(self._apply_provider_defaults)
        self._load_existing_values()
        self._apply_provider_defaults()

    def _current_provider(self) -> dict[str, str]:
        name = self.provider_combo.currentData()
        for provider in self.providers:
            if provider["name"] == name:
                return provider
        return self.providers[0]

    def _load_existing_values(self) -> None:
        values = _read_env_file(runtime_env_path())
        preferred = values.get("LLM_PROVIDER") or os.environ.get("LLM_PROVIDER", "")
        if preferred:
            index = self.provider_combo.findData(preferred)
            if index >= 0:
                self.provider_combo.setCurrentIndex(index)

    def _apply_provider_defaults(self) -> None:
        provider = self._current_provider()
        env_values = _read_env_file(runtime_env_path())
        env_var = provider["env_var"]
        key = env_values.get(env_var) or env_values.get("LLM_API_KEY") or os.environ.get(env_var, "")
        base_url = env_values.get("LLM_BASE_URL") or provider["base_url"]
        model = env_values.get("LLM_MODEL") or provider["model"]
        self.key_edit.setText(key)
        self.base_url_edit.setText(base_url)
        self.model_edit.setText(model)
        self.base_url_edit.setReadOnly(provider["name"] != "custom")

    def accept(self) -> None:
        provider = self._current_provider()
        api_key = self.key_edit.text().strip()
        base_url = self.base_url_edit.text().strip()
        model = self.model_edit.text().strip()
        if not api_key:
            QMessageBox.warning(self, "缺少 API Key", "请先填写 API Key。")
            return
        if not base_url:
            QMessageBox.warning(self, "缺少 Base URL", "请填写 Base URL。")
            return

        updates = {
            "LLM_PROVIDER": provider["name"],
            "LLM_BASE_URL": base_url,
            "LLM_MODEL": model,
            provider["env_var"]: api_key,
        }
        if provider["name"] == "custom":
            updates["LLM_API_KEY"] = api_key
        _write_env_values(runtime_env_path(), updates)
        super().accept()


class PathPicker(QWidget):
    def __init__(self, spec: FieldSpec, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.spec = spec
        self.line = QLineEdit()
        self.line.setPlaceholderText(spec.placeholder)
        self.button = QPushButton("浏览")
        self.button.clicked.connect(self.browse)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.line, 1)
        layout.addWidget(self.button)

    def browse(self) -> None:
        current = self.line.text().strip()
        start = current if current else str(Path.cwd())
        if self.spec.mode == "directory":
            value = QFileDialog.getExistingDirectory(self, self.spec.label, start)
        elif self.spec.mode == "save":
            value, _ = QFileDialog.getSaveFileName(self, self.spec.label, start, self.spec.filters)
        elif self.spec.mode == "any":
            value, _ = QFileDialog.getOpenFileName(self, self.spec.label, start, self.spec.filters)
            if not value:
                value = QFileDialog.getExistingDirectory(self, self.spec.label, start)
        else:
            value, _ = QFileDialog.getOpenFileName(self, self.spec.label, start, self.spec.filters)
        if value:
            self.line.setText(value)

    def value(self) -> str:
        return self.line.text().strip()


class TaskPage(QWidget):
    def __init__(self, spec: TaskSpec, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.spec = spec
        self.widgets: dict[str, QWidget] = {}

        layout = QVBoxLayout(self)
        title = QLabel(f"<h2>{spec.title}</h2><p>{spec.description}</p>")
        title.setWordWrap(True)
        layout.addWidget(title)

        frame = QFrame()
        form = QFormLayout(frame)
        growth_policy = getattr(
            getattr(QFormLayout, "FieldGrowthPolicy", QFormLayout),
            "AllNonFixedFieldsGrow",
        )
        form.setFieldGrowthPolicy(growth_policy)

        for field_spec in spec.fields:
            widget = self._make_widget(field_spec)
            self.widgets[field_spec.key] = widget
            form.addRow(field_spec.label, widget)

        layout.addWidget(frame)
        layout.addStretch(1)

    def _make_widget(self, spec: FieldSpec) -> QWidget:
        if spec.kind == "path":
            return PathPicker(spec)
        if spec.kind == "combo":
            combo = QComboBox()
            for value, label in spec.options:
                combo.addItem(label, value)
            index = combo.findData(spec.default)
            if index >= 0:
                combo.setCurrentIndex(index)
            return combo
        if spec.kind == "checkbox":
            checkbox = QCheckBox()
            checkbox.setChecked(bool(spec.default))
            return checkbox
        if spec.kind == "multiline":
            text = QTextEdit()
            text.setPlaceholderText(spec.placeholder)
            text.setFixedHeight(88)
            if spec.default:
                text.setPlainText(str(spec.default))
            return text
        line = QLineEdit()
        line.setText(str(spec.default or ""))
        line.setPlaceholderText(spec.placeholder)
        return line

    def values(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        for spec in self.spec.fields:
            widget = self.widgets[spec.key]
            if isinstance(widget, PathPicker):
                value: Any = widget.value()
            elif isinstance(widget, QComboBox):
                value = widget.currentData()
            elif isinstance(widget, QCheckBox):
                value = widget.isChecked()
            elif isinstance(widget, QTextEdit):
                value = widget.toPlainText().strip()
            elif isinstance(widget, QLineEdit):
                value = widget.text().strip()
            else:
                value = ""
            data[spec.key] = value
        return data

    def build_config(self) -> SkillConfig:
        values = self.values()
        input_path = ""
        output_path = None
        timeout = 300
        params: dict[str, Any] = {}

        for spec in self.spec.fields:
            value = values.get(spec.key)
            if value in ("", None) and spec.required:
                raise ValueError(f"请填写：{spec.label}")
            if value in ("", None):
                continue
            if spec.role == "input":
                input_path = str(value)
            elif spec.role == "output":
                output_path = str(value)
            elif spec.role == "timeout":
                timeout = int(float(str(value)))
            else:
                params[spec.key] = value

        if self.spec.skill_name == "algorithm_verification":
            params.setdefault("project_dir", "paper_verify")
            output_path = output_path or str(params["project_dir"])
        elif self.spec.skill_name == "deep_research":
            input_path = ""

        return SkillConfig(
            skill_name=self.spec.skill_name,
            input_path=input_path,
            output_path=output_path,
            params=params,
            timeout=timeout,
        )


class AgentPage(QWidget):
    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.artifact_history: list[str] = []

        layout = QVBoxLayout(self)
        title = QLabel(
            "<h2>Agent</h2>"
            "<p>输入自然语言指令，Agent 会自动拆解步骤、调用已配置的 API Key，"
            "并把上一步结果接到下一步继续执行。</p>"
        )
        title.setWordWrap(True)
        layout.addWidget(title)

        self.chat = QTextEdit()
        self.chat.setReadOnly(True)
        self.chat.setMinimumHeight(260)
        layout.addWidget(self.chat, 2)

        self.file_picker = PathPicker(
            FieldSpec(
                "agent_file",
                "附件",
                "path",
                role="input",
                filters="Documents/Data/Code (*.pdf *.tex *.md *.txt *.m *.mat *.npz *.npy *.csv *.json *.py);;All Files (*)",
            )
        )
        layout.addWidget(QLabel("可选附件"))
        layout.addWidget(self.file_picker)

        self.message = QTextEdit()
        self.message.setPlaceholderText("例如：审阅这篇论文，然后提取算法，生成 MATLAB，运行仿真，分析结果，最后生成 Word 报告")
        self.message.setFixedHeight(96)
        layout.addWidget(QLabel("指令"))
        layout.addWidget(self.message)

        self.hint = QLabel("提示：不重复选择文件时，Agent 会优先从上一步 output/artifacts 中寻找下一步需要的数据。")
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)

    def request(self) -> tuple[str, str, list[str]]:
        return (
            self.message.toPlainText().strip(),
            self.file_picker.value(),
            list(self.artifact_history),
        )

    def append_chat(self, role: str, text: str) -> None:
        safe = (
            str(text)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace("\n", "<br>")
        )
        self.chat.append(f"<b>{role}</b><br>{safe}<br>")

    def clear_input(self) -> None:
        self.message.clear()

    def remember_artifacts(self, artifacts: list[str]) -> None:
        for item in artifacts:
            if item and item not in self.artifact_history:
                self.artifact_history.append(item)
        self.artifact_history = self.artifact_history[-80:]


class SkillWorker(QThread):
    log = Signal(str)
    done = Signal(object)

    def __init__(self, config: SkillConfig):
        super().__init__()
        self.config = config

    def run(self) -> None:
        buffer = io.StringIO()
        try:
            self.log.emit(f"开始执行：{self.config.skill_name}")
            self.log.emit("参数：" + json.dumps(self.config.params, ensure_ascii=False, indent=2))
            registry = SkillRegistry()
            skill = registry.load(self.config.skill_name)
            with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
                result = skill.execute(self.config)
            captured = buffer.getvalue().strip()
            if captured:
                self.log.emit(captured)
            self.done.emit(result)
        except Exception as exc:
            captured = buffer.getvalue().strip()
            if captured:
                self.log.emit(captured)
            self.done.emit(
                SkillResult(
                    success=False,
                    summary=str(exc),
                    errors=[traceback.format_exc()],
                )
            )


class AgentWorker(QThread):
    log = Signal(str)
    pause_required = Signal(object)
    done = Signal(object)

    def __init__(self, message: str, attached_file: str = "", history: Optional[list[str]] = None):
        super().__init__()
        self.message = message
        self.attached_file = attached_file
        self.history = history or []
        self._resume_event = threading.Event()

    def resume(self) -> None:
        self._resume_event.set()

    def run(self) -> None:
        buffer = io.StringIO()
        artifacts: list[str] = []
        metrics: dict[str, Any] = {}
        errors: list[str] = []
        steps_report: list[dict[str, Any]] = []
        success = True

        try:
            parser = IntentParser()
            registry = SkillRegistry()
            steps = parser.parse_multi(self.message)
            if not steps:
                errors.append("Agent 没能理解这条指令。请描述要审阅、提取、复现、分析、画图或生成报告的任务。")
                self.done.emit({"success": False, "summary": "未识别到可执行步骤", "errors": errors, "artifacts": []})
                return

            plan = " -> ".join(step.get("description") or step.get("skill", "") for step in steps)
            self.log.emit("Agent 计划：" + plan)

            context_paths = [p for p in [self.attached_file] + self.history if p]
            original_input = self.attached_file

            for index, step in enumerate(steps, start=1):
                skill_name = step.get("skill", "")
                params = dict(step.get("params") or {})
                description = step.get("description") or skill_name
                self._apply_defaults(skill_name, params)
                input_path = self._resolve_input(skill_name, step, params, context_paths, original_input)
                timeout = int(float(params.pop("timeout", 600 if skill_name == "algorithm_verification" else 300)))
                output_path = params.pop("output_path", None)

                if skill_name == "algorithm_verification":
                    extracted_matlab = self._find_context_file("matlab_runner", context_paths)
                    if extracted_matlab:
                        params.setdefault("matlab_files", [extracted_matlab])
                        params.setdefault("force_matlab", True)
                        params.setdefault("allow_python_fallback", False)
                        params.setdefault("use_existing_matlab", True)
                        self._pause_before_verification(extracted_matlab, context_paths)

                if self._needs_input(skill_name, step) and not input_path:
                    msg = f"Step {index} ({skill_name}) 缺少输入文件，且无法从前序结果中找到合适数据。"
                    errors.append(msg)
                    steps_report.append({"step": index, "skill": skill_name, "success": False, "summary": msg})
                    success = False
                    break

                self.log.emit(f"\n[{index}/{len(steps)}] {description} -> {skill_name}")
                if input_path:
                    self.log.emit(f"输入：{input_path}")
                self.log.emit("参数：" + json.dumps(params, ensure_ascii=False, indent=2))

                config = SkillConfig(
                    skill_name=skill_name,
                    input_path=input_path or "",
                    output_path=output_path,
                    params=params,
                    timeout=timeout,
                )

                try:
                    skill = registry.load(skill_name)
                    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
                        result = skill.execute(config)
                    captured = buffer.getvalue().strip()
                    if captured:
                        self.log.emit(captured)
                    buffer.seek(0)
                    buffer.truncate(0)

                    result_paths = self._collect_result_paths(result)
                    context_paths.extend(result_paths)
                    artifacts.extend(result_paths)
                    metrics.update(result.metrics or {})
                    if result.errors:
                        errors.extend(result.errors)
                    success = success and bool(result.success)
                    steps_report.append({
                        "step": index,
                        "skill": skill_name,
                        "success": bool(result.success),
                        "summary": result.summary,
                        "input": input_path,
                        "artifacts": result_paths,
                    })
                    self.log.emit(("成功：" if result.success else "失败：") + (result.summary or "任务结束"))
                    if not result.success:
                        break
                except Exception as exc:
                    captured = buffer.getvalue().strip()
                    if captured:
                        self.log.emit(captured)
                    err = traceback.format_exc()
                    errors.append(err)
                    steps_report.append({"step": index, "skill": skill_name, "success": False, "summary": str(exc)})
                    success = False
                    break

            summary = "Agent 执行完成：" + " | ".join(
                f"{s['step']}.{s['skill']}={'OK' if s['success'] else 'FAIL'}" for s in steps_report
            )
            self.done.emit({
                "success": success and not errors,
                "summary": summary,
                "metrics": metrics,
                "errors": errors,
                "artifacts": list(dict.fromkeys(artifacts)),
                "steps": steps_report,
            })
        except Exception:
            self.done.emit({
                "success": False,
                "summary": "Agent 执行异常",
                "errors": [traceback.format_exc()],
                "artifacts": list(dict.fromkeys(artifacts)),
            })

    def _apply_defaults(self, skill_name: str, params: dict[str, Any]) -> None:
        if skill_name == "academic_paper_review":
            params.setdefault("review_standard", "ieee")
        elif skill_name == "algorithm_verification":
            params.setdefault("project_dir", f"agent_verify_{datetime.now():%Y%m%d_%H%M%S}")
            params.setdefault("threshold", 3.0)
            params.setdefault("localization_task", "auto")
            params.setdefault("measurement_model", "auto")
            params.setdefault("timeout", 600)
        elif skill_name == "simulation_analysis":
            params.setdefault("threshold", 3.0)
        elif skill_name == "chart_visualization":
            params.setdefault("chart_type", "cdf")
        elif skill_name == "deep_research":
            params.setdefault("query", self.message)
            params.setdefault("include_comparison", False)
        elif skill_name == "word_report":
            params.setdefault("title", "Agent Research Report")
            params.setdefault("aggregate", True)

    def _needs_input(self, skill_name: str, step: dict[str, Any]) -> bool:
        if skill_name == "deep_research":
            return False
        if skill_name == "chart_visualization":
            return False
        return bool(step.get("needs_file", skill_name not in IntentParser.NO_FILE_SKILLS)) or skill_name in {
            "matlab_runner",
            "simulation_analysis",
            "data_analysis",
            "code_documentation",
        }

    def _resolve_input(
        self,
        skill_name: str,
        step: dict[str, Any],
        params: dict[str, Any],
        context_paths: list[str],
        original_input: str,
    ) -> str:
        explicit = str(params.pop("input_path", "") or "").strip()
        if explicit and Path(explicit).exists():
            return explicit

        if skill_name in {"academic_paper_review", "algorithm_extraction", "algorithm_verification"} and original_input:
            original_path = Path(original_input)
            if original_path.exists() and original_path.suffix.lower() in AGENT_FILE_HINTS[skill_name]:
                return original_input

        if skill_name == "word_report":
            project_dir = self._latest_existing_dir(context_paths)
            if project_dir:
                return project_dir

        match = self._find_context_file(skill_name, context_paths)
        if match:
            return match

        if not self._needs_input(skill_name, step):
            return ""
        return ""

    def _find_context_file(self, skill_name: str, paths: list[str]) -> str:
        suffixes = AGENT_FILE_HINTS.get(skill_name, [])
        for raw in reversed(paths):
            if not raw:
                continue
            path = Path(raw)
            if path.is_file() and path.suffix.lower() in suffixes:
                return str(path)
            if path.is_dir():
                found = self._find_in_dir(path, suffixes)
                if found:
                    return str(found)
        return ""

    def _find_in_dir(self, path: Path, suffixes: list[str]) -> Optional[Path]:
        try:
            candidates = [
                child for child in path.rglob("*")
                if child.is_file() and child.suffix.lower() in suffixes
            ]
        except Exception:
            return None
        if not candidates:
            return None
        priority = {".m": 0, ".mat": 1, ".npz": 1, ".md": 2, ".docx": 3}
        candidates.sort(key=lambda p: (priority.get(p.suffix.lower(), 9), -p.stat().st_mtime))
        return candidates[0]

    def _latest_existing_dir(self, paths: list[str]) -> str:
        for raw in reversed(paths):
            path = Path(raw)
            if path.is_dir():
                return str(path)
            if path.is_file() and path.parent.exists():
                return str(path.parent)
        return ""

    def _collect_result_paths(self, result: SkillResult) -> list[str]:
        paths: list[str] = []
        if result.output_path:
            paths.append(str(result.output_path))
        paths.extend(str(item) for item in (result.artifacts or []) if item)
        return list(dict.fromkeys(paths))

    def _pause_before_verification(self, matlab_file: str, context_paths: list[str]) -> None:
        matlab_path = Path(matlab_file)
        payload = {
            "matlab_file": str(matlab_path),
            "folder": str(matlab_path.parent),
            "message": (
                "已生成并完成一致性检查的 MATLAB 代码。\n"
                "请打开源码确认论文参数、仿真设置、公式和输出字段；需要修改时直接保存文件。\n"
                "保存后点击“继续验证”，Agent 会调用本地 MATLAB 运行这份代码并使用结果继续分析。"
            ),
        }
        self.log.emit("\n[暂停] 等待你手动检查/修改 MATLAB 参数。")
        self.log.emit(f"MATLAB 源码：{matlab_path}")
        self.pause_required.emit(payload)
        self._resume_event.clear()
        self._resume_event.wait()
        self.log.emit("已继续：开始调用本地 MATLAB 验证代码。")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DeerFlow 通信领域 AI Agent 工具链")
        self.resize(1180, 760)
        self.worker: Optional[QThread] = None

        self.tabs = QTabWidget()
        self.agent_page = AgentPage()
        self.tabs.addTab(self.agent_page, "Agent")
        self.pages: list[TaskPage] = []
        for task in TASKS:
            page = TaskPage(task)
            self.pages.append(page)
            self.tabs.addTab(page, task.title)

        self.run_button = QPushButton("开始执行")
        self.run_button.clicked.connect(self.run_current_task)
        self.continue_button = QPushButton("继续验证")
        self.continue_button.setEnabled(False)
        self.continue_button.clicked.connect(self.continue_agent_verification)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(self.tabs, 1)
        left_layout.addWidget(self.run_button)
        left_layout.addWidget(self.continue_button)

        self.summary = QLabel("就绪")
        self.summary.setWordWrap(True)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)

        self.metrics_table = QTableWidget(0, 2)
        self.metrics_table.setHorizontalHeaderLabels(["指标", "值"])

        self.artifacts = QListWidget()
        self.artifacts.itemDoubleClicked.connect(self.open_item)

        open_file_btn = QPushButton("打开选中文件")
        open_file_btn.clicked.connect(self.open_selected)
        open_folder_btn = QPushButton("打开所在目录")
        open_folder_btn.clicked.connect(self.open_selected_folder)
        copy_btn = QPushButton("复制路径")
        copy_btn.clicked.connect(self.copy_selected_path)

        artifact_buttons = QHBoxLayout()
        artifact_buttons.addWidget(open_file_btn)
        artifact_buttons.addWidget(open_folder_btn)
        artifact_buttons.addWidget(copy_btn)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(QLabel("<h2>执行结果</h2>"))
        right_layout.addWidget(self.summary)
        right_layout.addWidget(QLabel("日志"))
        right_layout.addWidget(self.log_view, 3)
        right_layout.addWidget(QLabel("指标"))
        right_layout.addWidget(self.metrics_table, 1)
        right_layout.addWidget(QLabel("产物"))
        right_layout.addWidget(self.artifacts, 1)
        right_layout.addLayout(artifact_buttons)

        splitter = QSplitter(HORIZONTAL)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([470, 710])
        self.setCentralWidget(splitter)
        self._build_menu()
        self._apply_style()
        QTimer.singleShot(400, self.prompt_for_api_key_if_missing)

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("文件")
        api_action = QAction("配置 API Key", self)
        api_action.triggered.connect(self.configure_api_key)
        file_menu.addAction(api_action)
        file_menu.addSeparator()
        quit_action = QAction("退出", self)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        help_menu = self.menuBar().addMenu("帮助")
        about_action = QAction("关于", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def configure_api_key(self) -> bool:
        dialog = ApiKeyDialog(self)
        if exec_dialog(dialog):
            QMessageBox.information(self, "已保存", f"API Key 已保存到：\n{runtime_env_path()}")
            return True
        return False

    def prompt_for_api_key_if_missing(self) -> None:
        if has_llm_api_key():
            return
        result = QMessageBox.question(
            self,
            "需要配置 API Key",
            "未检测到 API Key。论文审阅、算法提取、算法复现和深度研究会使用大模型。\n\n是否现在添加 API Key？",
            YES_BUTTON | NO_BUTTON,
            YES_BUTTON,
        )
        if result == YES_BUTTON:
            self.configure_api_key()

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow { background: #f7f8fb; }
            QLabel { color: #1f2937; }
            QTabWidget::pane, QFrame, QPlainTextEdit, QTableWidget, QListWidget {
                background: #ffffff;
                border: 1px solid #d8dee8;
                border-radius: 6px;
            }
            QLineEdit, QTextEdit, QComboBox {
                min-height: 30px;
                border: 1px solid #c8d0dc;
                border-radius: 4px;
                padding: 4px 8px;
                background: #ffffff;
            }
            QPushButton {
                min-height: 30px;
                border-radius: 4px;
                padding: 5px 12px;
                background: #2563eb;
                color: #ffffff;
                border: 1px solid #1d4ed8;
            }
            QPushButton:disabled { background: #94a3b8; border-color: #94a3b8; }
            """
        )

    def show_about(self) -> None:
        QMessageBox.information(
            self,
            "关于",
            "DeerFlow 通信领域 AI Agent 工具链 Qt 桌面版\n\n"
            "界面负责参数录入、任务调度和结果展示；核心算法仍复用现有 deerflow_skills 技能模块。",
        )

    def run_current_task(self) -> None:
        if self.worker and self.worker.isRunning():
            QMessageBox.warning(self, "正在执行", "当前任务尚未完成。")
            return

        current = self.tabs.currentWidget()
        if current is self.agent_page:
            self.run_agent_task()
            return

        page = current
        if not isinstance(page, TaskPage):
            return
        if page.spec.skill_name in LLM_REQUIRED_SKILLS and not has_llm_api_key():
            added = self.configure_api_key()
            if not added:
                QMessageBox.information(
                    self,
                    "已取消执行",
                    "该功能需要 API Key。添加后再点击“开始执行”。",
                )
                return
        try:
            config = page.build_config()
        except Exception as exc:
            QMessageBox.warning(self, "参数不完整", str(exc))
            return

        self.log_view.clear()
        self.artifacts.clear()
        self.metrics_table.setRowCount(0)
        self.summary.setText("运行中...")
        self.run_button.setEnabled(False)

        self.worker = SkillWorker(config)
        self.worker.log.connect(self.append_log)
        self.worker.done.connect(self.show_result)
        self.worker.start()

    def run_agent_task(self) -> None:
        message, attached_file, history = self.agent_page.request()
        if not message:
            QMessageBox.warning(self, "缺少指令", "请先输入你希望 Agent 完成的自然语言指令。")
            return
        if not has_llm_api_key():
            added = self.configure_api_key()
            if not added:
                QMessageBox.information(self, "已取消执行", "Agent 需要 API Key 来理解自然语言并规划步骤。")
                return

        self.log_view.clear()
        self.artifacts.clear()
        self.metrics_table.setRowCount(0)
        self.summary.setText("Agent 运行中...")
        self.run_button.setEnabled(False)
        self.agent_page.append_chat("你", message)
        if attached_file:
            self.agent_page.append_chat("附件", attached_file)
        self.agent_page.clear_input()

        self.worker = AgentWorker(message, attached_file, history)
        self.worker.log.connect(self.append_log)
        self.worker.pause_required.connect(self.handle_agent_pause)
        self.worker.done.connect(self.show_agent_result)
        self.worker.start()

    def append_log(self, text: str) -> None:
        self.log_view.appendPlainText(text)

    def handle_agent_pause(self, payload: dict[str, Any]) -> None:
        matlab_file = str(payload.get("matlab_file", ""))
        folder = str(payload.get("folder", ""))
        message = str(payload.get("message", "Agent 已暂停，等待你确认后继续。"))
        self.summary.setText("已暂停：请检查 MATLAB 代码，保存后点击“继续验证”")
        self.continue_button.setEnabled(True)
        if matlab_file:
            self._add_artifact(matlab_file)
            self.append_log(f"\n{message}\n\nMATLAB 源码：{matlab_file}")
            path = Path(matlab_file)
            if path.exists():
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve())))
        if folder:
            self._add_artifact(folder)

    def continue_agent_verification(self) -> None:
        if isinstance(self.worker, AgentWorker):
            self.continue_button.setEnabled(False)
            self.summary.setText("Agent 继续验证中...")
            self.worker.resume()

    def show_result(self, result: SkillResult) -> None:
        self.run_button.setEnabled(True)
        self.continue_button.setEnabled(False)
        status = "成功" if result.success else "失败"
        self.summary.setText(f"{status}：{result.summary or '任务结束'}")
        if result.output_path:
            self._add_artifact(result.output_path)
        for artifact in result.artifacts:
            self._add_artifact(artifact)
        if result.errors:
            self.append_log("\n错误信息：\n" + "\n".join(result.errors))

        self.metrics_table.setRowCount(0)
        for key, value in (result.metrics or {}).items():
            row = self.metrics_table.rowCount()
            self.metrics_table.insertRow(row)
            self.metrics_table.setItem(row, 0, QTableWidgetItem(str(key)))
            self.metrics_table.setItem(row, 1, QTableWidgetItem(str(value)))
        self.metrics_table.resizeColumnsToContents()

    def show_agent_result(self, data: dict[str, Any]) -> None:
        self.run_button.setEnabled(True)
        self.continue_button.setEnabled(False)
        success = bool(data.get("success"))
        self.summary.setText(("成功：" if success else "失败：") + data.get("summary", "Agent 任务结束"))

        artifacts = list(data.get("artifacts") or [])
        self.agent_page.remember_artifacts(artifacts)
        for artifact in artifacts:
            self._add_artifact(artifact)

        if data.get("errors"):
            self.append_log("\n错误信息：\n" + "\n".join(str(e) for e in data["errors"]))

        self.metrics_table.setRowCount(0)
        for key, value in (data.get("metrics") or {}).items():
            row = self.metrics_table.rowCount()
            self.metrics_table.insertRow(row)
            self.metrics_table.setItem(row, 0, QTableWidgetItem(str(key)))
            self.metrics_table.setItem(row, 1, QTableWidgetItem(str(value)))
        self.metrics_table.resizeColumnsToContents()

        lines = [data.get("summary", "")]
        for step in data.get("steps", []):
            lines.append(
                f"{step.get('step')}. {step.get('skill')} - "
                f"{'OK' if step.get('success') else 'FAIL'} - {step.get('summary', '')}"
            )
        if artifacts:
            lines.append("产物：")
            lines.extend(artifacts[:12])
        self.agent_page.append_chat("Agent", "\n".join(line for line in lines if line))

    def _add_artifact(self, path: str) -> None:
        if not path:
            return
        item = QListWidgetItem(str(path))
        item.setData(USER_ROLE, str(path))
        self.artifacts.addItem(item)

    def _selected_path(self) -> Optional[Path]:
        item = self.artifacts.currentItem()
        if not item:
            return None
        raw = item.data(USER_ROLE) or item.text()
        return Path(str(raw))

    def open_item(self, item: QListWidgetItem) -> None:
        raw = item.data(USER_ROLE) or item.text()
        self._open_path(Path(str(raw)))

    def open_selected(self) -> None:
        path = self._selected_path()
        if path:
            self._open_path(path)

    def open_selected_folder(self) -> None:
        path = self._selected_path()
        if not path:
            return
        folder = path if path.is_dir() else path.parent
        self._open_path(folder)

    def copy_selected_path(self) -> None:
        path = self._selected_path()
        if path:
            QApplication.clipboard().setText(str(path))
            self.statusBar().showMessage("路径已复制", 1800)

    def _open_path(self, path: Path) -> None:
        if not path.exists():
            QMessageBox.warning(self, "无法打开", f"路径不存在：{path}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve())))


def main() -> int:
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    app = QApplication(sys.argv)
    app.setApplicationName("DeerFlow Qt")
    window = MainWindow()
    window.show()
    if hasattr(app, "exec"):
        return app.exec()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
