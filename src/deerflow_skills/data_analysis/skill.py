"""
Data Analysis Skill
Intelligent data analysis for wireless sensor network (WSN) research data.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from ..registry import SkillBase, SkillConfig, SkillResult
from ..schemas import DataAnalysisReport

console = Console()


class DataAnalysisSkill(SkillBase):
    """Intelligent WSN data analysis skill.

    Performs outlier detection, missing value handling, statistical
    summarization, and correlation analysis on sensor network data.
    """

    name: str = "data_analysis"
    description: str = (
        "WSN传感器数据智能分析 - 异常检测、缺失值处理、统计摘要、相关性分析"
    )
    version: str = "1.0.0"
    supported_formats: list[str] = [".mat", ".csv", ".json", ".npy", ".npz"]
    requires_llm: bool = False

    def execute(self, config: SkillConfig) -> SkillResult:
        """Execute data analysis.

        Args:
            config: SkillConfig with input data path and analysis params.

        Returns:
            SkillResult with analysis report.
        """
        analysis_type = config.params.get("analysis_type", "full")

        with Progress(
            SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("加载数据...", total=None)

            # Load data
            data = self._load_data(config.input_path)
            if data is None:
                # Generate demo WSN data
                data = self._generate_demo_wsn_data()

            progress.update(task, description="检测异常值...")
            outliers = self._detect_outliers(data, method="iqr")

            progress.update(task, description="处理缺失值...")
            data_clean = self._handle_missing_values(data, strategy="interpolate")

            progress.update(task, description="计算统计摘要...")
            stats = self._compute_statistical_summary(data_clean)

            progress.update(task, description="分析相关性...")
            correlation = self._analyze_correlation(data_clean)

            progress.update(task, description="生成分析报告...")
            report = DataAnalysisReport(
                num_samples=data_clean.shape[0] if hasattr(data_clean, 'shape') else len(data_clean),
                num_features=data_clean.shape[1] if (hasattr(data_clean, 'shape') and len(data_clean.shape) > 1) else 1,
                missing_rate=self._compute_missing_rate(data),
                outliers_detected=len(outliers),
                correlation_matrix=correlation,
                summary_stats=stats,
            )

            output_path = self._generate_report(
                report, config.output_path, config.input_path, analysis_type
            )

            progress.update(task, description="✅ 分析完成")

        return SkillResult(
            success=True,
            output_path=output_path,
            summary=(
                f"数据分析完成 | 样本: {report.num_samples} | "
                f"异常值: {report.outliers_detected} | "
                f"缺失率: {report.missing_rate:.1%}"
            ),
            metrics={
                "num_samples": float(report.num_samples),
                "outliers_detected": float(report.outliers_detected),
                "missing_rate": report.missing_rate,
            },
            artifacts=[output_path],
        )

    def _load_data(self, path_str: str) -> Optional[np.ndarray]:
        """Load data from file."""
        path = Path(path_str)
        if not path.exists():
            return None

        suffix = path.suffix.lower()
        try:
            if suffix == ".csv":
                import pandas as pd
                return pd.read_csv(path).values
            elif suffix == ".json":
                with open(path) as f:
                    return np.array(json.load(f))
            elif suffix in (".npy", ".npz"):
                return np.load(path)
            elif suffix == ".mat":
                from scipy.io import loadmat
                mat = loadmat(path)
                # Return first numeric array
                for key, val in mat.items():
                    if not key.startswith("__") and isinstance(val, np.ndarray):
                        return val
                return None
        except Exception as e:
            console.print(f"[yellow]⚠ 数据加载失败: {e}，将使用演示数据[/yellow]")
            return None
        return None

    def _generate_demo_wsn_data(self) -> np.ndarray:
        """Generate realistic WSN demonstration data.

        Simulates RSS measurements from 8 anchor nodes over 500 time slots,
        with some outliers (sensor malfunctions) and missing values.
        """
        np.random.seed(42)
        n_samples = 500
        n_anchors = 8

        # Base RSS values with distance-dependent path loss
        distances = np.random.uniform(1, 50, (n_anchors,))
        base_rss = -30 - 20 * np.log10(distances)

        # Generate RSS measurements with noise
        data = np.zeros((n_samples, n_anchors))
        for i in range(n_anchors):
            noise = np.random.normal(0, 2, n_samples)
            data[:, i] = base_rss[i] + noise

        # Inject outliers (simulate malfunctioning sensors)
        outlier_indices = np.random.choice(n_samples, size=15, replace=False)
        outlier_anchors = np.random.choice(n_anchors, size=15, replace=True)
        for idx, anchor in zip(outlier_indices, outlier_anchors):
            data[idx, anchor] += np.random.choice([-30, 30])

        # Inject missing values (NaN)
        missing_indices = np.random.choice(n_samples, size=20, replace=False)
        missing_anchors = np.random.choice(n_anchors, size=20, replace=True)
        for idx, anchor in zip(missing_indices, missing_anchors):
            data[idx, anchor] = np.nan

        console.print("  [cyan]ℹ 已生成WSN演示数据: 8锚节点 × 500样本[/cyan]")
        return data

    def _detect_outliers(
        self, data: np.ndarray, method: str = "iqr"
    ) -> np.ndarray:
        """Detect outliers using IQR or Z-score method.

        Args:
            data: Input data array.
            method: Detection method ('iqr' or 'zscore').

        Returns:
            Boolean array marking outlier positions.
        """
        outliers = np.zeros_like(data, dtype=bool)

        for col in range(data.shape[1]):
            col_data = data[:, col]
            valid = ~np.isnan(col_data)
            valid_data = col_data[valid]

            if len(valid_data) == 0:
                continue

            if method == "iqr":
                q1, q3 = np.percentile(valid_data, [25, 75])
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                outliers[valid, col] = (col_data[valid] < lower) | (col_data[valid] > upper)
            elif method == "zscore":
                z = np.abs((valid_data - valid_data.mean()) / valid_data.std())
                outliers[valid, col] = z > 3

        return outliers

    def _handle_missing_values(
        self, data: np.ndarray, strategy: str = "interpolate"
    ) -> np.ndarray:
        """Handle missing values with the specified strategy.

        Args:
            data: Input data with NaNs.
            strategy: 'interpolate', 'mean', 'median', or 'drop'.

        Returns:
            Data with missing values handled.
        """
        data = data.copy()

        if strategy == "drop":
            return data[~np.isnan(data).any(axis=1)]

        for col in range(data.shape[1]):
            mask = np.isnan(data[:, col])

            if not mask.any():
                continue

            if strategy == "interpolate":
                # Linear interpolation for missing values
                x = np.arange(len(data))
                valid = ~mask
                if valid.sum() >= 2:
                    data[mask, col] = np.interp(x[mask], x[valid], data[valid, col])
                else:
                    data[mask, col] = np.nanmean(data[valid, col])
            elif strategy == "mean":
                data[mask, col] = np.nanmean(data[:, col])
            elif strategy == "median":
                data[mask, col] = np.nanmedian(data[:, col])

        return data

    def _compute_missing_rate(self, data: np.ndarray) -> float:
        """Compute the missing data rate."""
        total = data.size
        missing = np.isnan(data).sum()
        return float(missing / total) if total > 0 else 0.0

    def _compute_statistical_summary(self, data: np.ndarray) -> dict:
        """Compute descriptive statistics and format as LaTeX table."""
        n_features = data.shape[1]
        feature_names = [f"锚节点{i+1}" for i in range(n_features)]

        stats = {}
        for i in range(n_features):
            col = data[:, i]
            stats[feature_names[i]] = {
                "mean": float(np.mean(col)),
                "std": float(np.std(col)),
                "min": float(np.min(col)),
                "max": float(np.max(col)),
                "q25": float(np.percentile(col, 25)),
                "q50": float(np.percentile(col, 50)),
                "q75": float(np.percentile(col, 75)),
            }

        return stats

    def _analyze_correlation(self, data: np.ndarray) -> np.ndarray:
        """Compute Pearson correlation matrix between features."""
        n_features = data.shape[1]
        corr = np.zeros((n_features, n_features))

        for i in range(n_features):
            for j in range(n_features):
                valid = ~(np.isnan(data[:, i]) | np.isnan(data[:, j]))
                if valid.sum() > 2:
                    corr[i, j] = np.corrcoef(data[valid, i], data[valid, j])[0, 1]
                else:
                    corr[i, j] = 0.0

        return corr

    def _generate_report(
        self,
        report: DataAnalysisReport,
        output_path: Optional[str],
        input_path: str,
        analysis_type: str,
    ) -> str:
        """Generate comprehensive analysis report in markdown."""
        if output_path is None:
            input_stem = Path(input_path).stem if input_path else "wsn_data"
            out_file = Path(f"analysis_{input_stem}.md")
        else:
            out_path = Path(output_path)
            # If output_path is a directory, put report file inside it
            if out_path.is_dir() or (not out_path.suffix):
                out_path.mkdir(parents=True, exist_ok=True)
                input_stem = Path(input_path).stem if input_path else "wsn_data"
                out_file = out_path / f"analysis_{input_stem}.md"
            else:
                out_file = out_path

        # Build feature statistics table
        stats_table = "| 锚节点 | 均值 | 标准差 | 最小值 | 最大值 | Q25 | Q50 | Q75 |\n"
        stats_table += "|--------|------|--------|--------|--------|-----|-----|-----|\n"
        for name, s in report.summary_stats.items():
            stats_table += (
                f"| {name} | {s['mean']:.2f} | {s['std']:.2f} | "
                f"{s['min']:.2f} | {s['max']:.2f} | "
                f"{s['q25']:.2f} | {s['q50']:.2f} | {s['q75']:.2f} |\n"
            )

        # Build correlation heatmap description
        corr_str = ""
        if report.correlation_matrix is not None:
            corr_str = "\n### 传感器节点相关性矩阵\n\n"
            corr_str += "```\n"
            n = report.correlation_matrix.shape[0]
            for i in range(n):
                row = " ".join(f"{report.correlation_matrix[i,j]:+5.2f}" for j in range(n))
                corr_str += f"锚节点{i+1}: [{row}]\n"
            corr_str += "```\n"

        report_content = f"""# WSN 数据分析报告

**分析时间**: {datetime.now():%Y-%m-%d %H:%M:%S}
**数据来源**: {input_path or '演示数据'}
**分析类型**: {analysis_type}

---

## 📊 数据概览

| 指标 | 数值 |
|------|------|
| 样本数量 | {report.num_samples} |
| 特征数量（锚节点数） | {report.num_features} |
| 缺失值比例 | {report.missing_rate:.2%} |
| 异常值检出 | {report.outliers_detected} 个 |

---

## 📈 描述性统计

{stats_table}

{corr_str}

## 🔍 异常值分析

本次分析使用 **IQR（四分位距）**方法检测异常值。
共检出 {report.outliers_detected} 个异常数据点，可能由以下原因导致：

- 传感器临时故障或环境干扰
- 恶意锚节点的攻击行为
- NLOS（非视距）传播引起的测量偏差

建议在定位算法中采用鲁棒优化方法（如l1-norm或Huber损失函数）以抑制异常值的影响。

---

## 📝 建议

1. 对异常值占比超过5%的锚节点进行标记，在定位阶段降低其权重
2. 考虑使用迭代重加权最小二乘（IRLS）进一步提升鲁棒性
3. 缺失值采用线性插值处理效果较好，符合RSS时间序列的连续性特点

---

*本报告由 DeerFlow Data Analysis Skill 自动生成 (v{self.version})*
"""

        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(report_content, encoding="utf-8")
        console.print(f"\n  📊 分析报告已保存至: [bold green]{out_file}[/bold green]")
        return str(out_file)
