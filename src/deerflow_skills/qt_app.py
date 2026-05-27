"""Qt desktop application for the DeerFlow communication skill toolchain."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


try:  # PySide6 first: it is the official Qt for Python binding.
    from PySide6.QtCore import Qt, QThread, Signal, QUrl
    from PySide6.QtGui import QAction, QDesktopServices
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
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
        from PyQt6.QtCore import Qt, QThread, pyqtSignal as Signal, QUrl
        from PyQt6.QtGui import QAction, QDesktopServices
        from PyQt6.QtWidgets import (
            QApplication,
            QCheckBox,
            QComboBox,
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
            from PyQt5.QtCore import Qt, QThread, pyqtSignal as Signal, QUrl
            from PyQt5.QtGui import QDesktopServices
            from PyQt5.QtWidgets import (
                QAction,
                QApplication,
                QCheckBox,
                QComboBox,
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


USER_ROLE = getattr(getattr(Qt, "ItemDataRole", Qt), "UserRole")
HORIZONTAL = getattr(getattr(Qt, "Orientation", Qt), "Horizontal")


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


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DeerFlow 通信领域 AI Agent 工具链")
        self.resize(1180, 760)
        self.worker: Optional[SkillWorker] = None

        self.tabs = QTabWidget()
        self.pages: list[TaskPage] = []
        for task in TASKS:
            page = TaskPage(task)
            self.pages.append(page)
            self.tabs.addTab(page, task.title)

        self.run_button = QPushButton("开始执行")
        self.run_button.clicked.connect(self.run_current_task)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(self.tabs, 1)
        left_layout.addWidget(self.run_button)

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

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("文件")
        quit_action = QAction("退出", self)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        help_menu = self.menuBar().addMenu("帮助")
        about_action = QAction("关于", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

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
        page = self.pages[self.tabs.currentIndex()]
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

    def append_log(self, text: str) -> None:
        self.log_view.appendPlainText(text)

    def show_result(self, result: SkillResult) -> None:
        self.run_button.setEnabled(True)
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
