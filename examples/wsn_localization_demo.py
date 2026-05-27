#!/usr/bin/env python3
"""
WSN Robust Localization Demo
Demonstrates the DeerFlow AI Agent Toolchain for wireless sensor network research.

This script simulates a WSN localization scenario with malicious anchor nodes
and evaluates the robust weighted least squares algorithm vs. traditional methods.

Usage:
    python wsn_localization_demo.py [--n_anchors 8] [--n_samples 500] [--malicious_ratio 0.2]
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
from rich.console import Console
from rich.table import Table
from rich.progress import track

console = Console()


# ──────────────────────────────────────────────────────────────────────────────
# Simulated WSN Localization Engine
# ──────────────────────────────────────────────────────────────────────────────


def generate_wsn_scenario(
    n_anchors: int = 8,
    target_pos: np.ndarray = np.array([2.5, 3.0]),
    field_size: float = 10.0,
    malicious_ratio: float = 0.2,
    noise_std: float = 2.0,
    nlos_bias: float = 15.0,
    seed: int = 42,
) -> dict:
    """Generate a WSN localization scenario with RSS measurements.

    Args:
        n_anchors: Number of anchor nodes.
        target_pos: True target position (x, y).
        field_size: Side length of square deployment field.
        malicious_ratio: Fraction of anchors that are malicious.
        noise_std: Standard deviation of RSS measurement noise (dB).
        nlos_bias: Additional RSS bias for NLOS links (dB).
        seed: Random seed for reproducibility.

    Returns:
        Dictionary containing anchor positions, RSS measurements, and metadata.
    """
    rng = np.random.default_rng(seed)

    # Place anchors uniformly in the field
    anchor_positions = rng.uniform(0, field_size, (n_anchors, 2))
    distances = np.linalg.norm(anchor_positions - target_pos, axis=1)
    distances = np.maximum(distances, 0.1)  # Avoid log10(0)

    # RSS model: P_rx = P_ref - 10 * n * log10(d) + noise
    P_ref = -30  # dBm at 1m
    path_loss_exponent = 2.0
    true_rss = P_ref - 10 * path_loss_exponent * np.log10(distances)

    # Add measurement noise
    rss_measurements = true_rss + rng.normal(0, noise_std, n_anchors)

    # Mark some anchors as malicious (inject large biases)
    n_malicious = int(n_anchors * malicious_ratio)
    malicious_indices = rng.choice(n_anchors, size=n_malicious, replace=False)
    is_malicious = np.zeros(n_anchors, dtype=bool)
    is_malicious[malicious_indices] = True
    rss_measurements[malicious_indices] += rng.choice([-25, 25], n_malicious)

    # Simulate NLOS bias for some links
    n_nlos = max(2, n_anchors // 3)
    nlos_indices = rng.choice(n_anchors, size=n_nlos, replace=False)
    rss_measurements[nlos_indices] -= nlos_bias

    return {
        "anchor_positions": anchor_positions,
        "target_position": target_pos,
        "true_distances": distances,
        "rss_measurements": rss_measurements,
        "is_malicious": is_malicious,
        "nlos_indices": nlos_indices,
        "config": {
            "P_ref": P_ref,
            "path_loss_exponent": path_loss_exponent,
            "noise_std": noise_std,
            "nlos_bias": nlos_bias,
        },
    }


def traditional_ls_localization(
    rss: np.ndarray,
    anchors: np.ndarray,
    P_ref: float = -30,
    alpha: float = 2.0,
) -> np.ndarray:
    """Traditional least squares localization (no outlier handling).

    Estimates distances from RSS using the path loss model, then solves
    the linearized LS problem.

    Args:
        rss: RSS measurements in dBm.
        anchors: Anchor positions (N x 2).
        P_ref: Reference power at 1m.
        alpha: Path loss exponent.

    Returns:
        Estimated target position (2,).
    """
    est_distances = 10 ** ((P_ref - rss) / (10 * alpha))
    A = -2 * (anchors[1:] - anchors[0])
    b = (
        est_distances[1:] ** 2 - est_distances[0] ** 2
        - np.sum(anchors[1:] ** 2, axis=1) + np.sum(anchors[0] ** 2)
    )
    try:
        return np.linalg.lstsq(A, b, rcond=None)[0]
    except np.linalg.LinAlgError:
        return np.mean(anchors, axis=0)


def robust_wls_localization(
    rss: np.ndarray,
    anchors: np.ndarray,
    P_ref: float = -30,
    alpha: float = 2.0,
    penalty_weight: float = 1.0,
    n_iterations: int = 5,
) -> np.ndarray:
    """Robust Weighted Least Squares localization with l1-norm penalty.

    Iteratively reweights measurements to suppress malicious anchor influence.

    Args:
        rss: RSS measurements in dBm.
        anchors: Anchor positions (N x 2).
        P_ref: Reference power at 1m.
        alpha: Path loss exponent.
        penalty_weight: Strength of l1 penalty on residuals.
        n_iterations: Number of IRLS iterations.

    Returns:
        Estimated target position (2,).
    """
    n_anchors = len(rss)
    est_distances = 10 ** ((P_ref - rss) / (10 * alpha))
    weights = np.ones(n_anchors)
    position = np.mean(anchors, axis=0)

    for iteration in range(n_iterations):
        # Build weighted least squares system
        A = -2 * (anchors[1:] - anchors[0])
        b = (
            est_distances[1:] ** 2 - est_distances[0] ** 2
            - np.sum(anchors[1:] ** 2, axis=1) + np.sum(anchors[0] ** 2)
        )

        # Weight each equation by the geometric mean of anchor pair weights
        W_diag = np.sqrt(weights[1:] * weights[0])
        W = np.diag(W_diag)

        try:
            position = np.linalg.lstsq(W @ A, W @ b, rcond=None)[0]
        except np.linalg.LinAlgError:
            break

        # Update weights: down-weight anchors with large residuals
        residuals = np.abs(
            np.linalg.norm(anchors - position, axis=1) - est_distances
        )
        weights = 1.0 / (residuals + penalty_weight)
        weights /= weights.sum()  # Normalize

    return position


def evaluate_localization(
    scenario: dict,
    n_monte_carlo: int = 200,
) -> dict:
    """Run Monte Carlo simulations comparing LS vs Robust WLS.

    Args:
        scenario: Base scenario dictionary.
        n_monte_carlo: Number of Monte Carlo trials.

    Returns:
        Dictionary with RMSE statistics for both methods.
    """
    ls_errors = []
    robust_errors = []
    rng = np.random.default_rng(42)

    cfg = scenario["config"]

    for _ in track(range(n_monte_carlo), description="Running Monte Carlo..."):
        # Regenerate noise for this trial
        noise = rng.normal(0, cfg["noise_std"], len(scenario["rss_measurements"]))
        P_ref = cfg["P_ref"]
        alpha = cfg["path_loss_exponent"]
        true_rss = P_ref - 10 * alpha * np.log10(
            np.maximum(np.linalg.norm(scenario["anchor_positions"] - scenario["target_position"], axis=1), 0.1)
        )
        rss_trial = true_rss + noise

        # Inject malicious biases
        rss_trial[scenario["is_malicious"]] += rng.choice([-25, 25], scenario["is_malicious"].sum())
        rss_trial[scenario["nlos_indices"]] -= cfg["nlos_bias"]

        # Traditional LS
        ls_pos = traditional_ls_localization(rss_trial, scenario["anchor_positions"], P_ref, alpha)
        ls_errors.append(np.linalg.norm(ls_pos - scenario["target_position"]))

        # Robust WLS
        robust_pos = robust_wls_localization(rss_trial, scenario["anchor_positions"], P_ref, alpha)
        robust_errors.append(np.linalg.norm(robust_pos - scenario["target_position"]))

    ls_errors = np.array(ls_errors)
    robust_errors = np.array(robust_errors)

    return {
        "ls": {
            "rmse": float(np.sqrt(np.mean(ls_errors**2))),
            "median": float(np.median(ls_errors)),
            "p90": float(np.percentile(ls_errors, 90)),
            "std": float(np.std(ls_errors)),
        },
        "robust": {
            "rmse": float(np.sqrt(np.mean(robust_errors**2))),
            "median": float(np.median(robust_errors)),
            "p90": float(np.percentile(robust_errors, 90)),
            "std": float(np.std(robust_errors)),
        },
    }


# ──────────────────────────────────────────────────────────────────────────────
# Integration with DeerFlow Skills (import if available)
# ──────────────────────────────────────────────────────────────────────────────


def run_skill_demos(scenario: dict, results: dict):
    """Demonstrate integration with DeerFlow skill modules."""
    console.print("\n[bold cyan]🔧 激活 DeerFlow 技能模块[/bold cyan]\n")

    try:
        from deerflow_skills.chart_visualization.skill import ChartVisualizationSkill
        from deerflow_skills.data_analysis.skill import DataAnalysisSkill

        # 1. Chart Visualization
        chart_skill = ChartVisualizationSkill()
        vis_result = chart_skill.visualize_rmse_snr(
            rmse_values=np.array([results["ls"]["rmse"], results["robust"]["rmse"]]),
            labels=["Traditional LS", "Robust WLS"],
            title="Localization RMSE Comparison",
            output_path=str(Path(__file__).parent / "rmse_comparison.png"),
        )
        console.print(f"  📈 [green]✓[/green] 图表生成: {vis_result}")

        # 2. Data Analysis
        data_skill = DataAnalysisSkill()
        demo_data = np.random.default_rng(42).normal(-60, 5, (100, scenario["anchor_positions"].shape[0]))
        # Inject some outliers
        demo_data[10, 2] = -120
        demo_data[20, 5] = -20
        analysis_result = data_skill.execute(demo_data, analysis_type="outlier_detection")
        console.print(f"  📊 [green]✓[/green] {analysis_result.summary}")

    except ImportError as e:
        console.print(f"  [yellow]⚠ DeerFlow 技能导入失败: {e}[/yellow]")
        console.print("  [dim](在开发模式下运行，技能演示需要完整安装)[/dim]")

    try:
        from deerflow_skills.academic_paper_review.skill import AcademicPaperReviewSkill

        review_skill = AcademicPaperReviewSkill()
        # Generate a simulated paper to review
        paper_path = Path(__file__).parent / "demo_paper.md"
        paper_path.write_text(
            "# Robust WSN Localization via Weighted Least Squares with Convex Optimization\n\n"
            "## Abstract\n"
            "We propose a robust localization algorithm for wireless sensor networks...\n\n"
            "Keywords: convex optimization, weighted least squares, robust localization, WSN, NLOS, Cramér-Rao lower bound\n"
        )
        review_result = review_skill.review_paper(str(paper_path))
        console.print(f"  📄 [green]✓[/green] 论文审阅完成: 综合评分 {review_result.overall_score}/100, 建议: {review_result.recommendation}")
        paper_path.unlink()

    except ImportError:
        pass


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="WSN 鲁棒定位算法演示 - DeerFlow AI Agent 工具链",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--n_anchors", type=int, default=8, help="锚节点数量 (默认: 8)")
    parser.add_argument("--malicious_ratio", type=float, default=0.2, help="恶意锚节点比例 (默认: 0.2)")
    parser.add_argument("--n_monte_carlo", type=int, default=200, help="蒙特卡洛试验次数 (默认: 200)")
    parser.add_argument("--noise_std", type=float, default=2.0, help="RSS噪声标准差 (默认: 2.0 dB)")
    parser.add_argument("--nlos_bias", type=float, default=15.0, help="NLOS偏置 (默认: 15.0 dB)")
    parser.add_argument("--skip_skills", action="store_true", help="跳过 DeerFlow 技能演示")
    args = parser.parse_args()

    console.print()
    console.rule("[bold blue]DeerFlow AI Agent 工具链 — WSN 鲁棒定位演示[/bold blue]")
    console.print()

    # ── Scenario Setup ────────────────────────────────────────────────────────
    console.print("[bold]📡 场景配置[/bold]")
    scenario = generate_wsn_scenario(
        n_anchors=args.n_anchors,
        malicious_ratio=args.malicious_ratio,
        noise_std=args.noise_std,
        nlos_bias=args.nlos_bias,
    )

    table = Table(title="WSN 定位场景参数")
    table.add_column("参数", style="cyan")
    table.add_column("值", style="green")
    table.add_row("锚节点数", str(args.n_anchors))
    table.add_row("恶意节点数", str(scenario["is_malicious"].sum()))
    table.add_row("NLOS 链路数", str(len(scenario["nlos_indices"])))
    table.add_row("恶意节点比例", f"{args.malicious_ratio:.0%}")
    table.add_row("目标位置", f"({scenario['target_position'][0]:.1f}, {scenario['target_position'][1]:.1f})")
    table.add_row("RSS 噪声 σ", f"{args.noise_std:.1f} dB")
    table.add_row("NLOS 偏置", f"{args.nlos_bias:.1f} dB")
    table.add_row("蒙特卡洛次数", str(args.n_monte_carlo))
    console.print(table)
    console.print()

    # ── Monte Carlo Evaluation ─────────────────────────────────────────────────
    console.print("[bold]🔬 蒙特卡洛仿真评估[/bold]")
    results = evaluate_localization(scenario, n_monte_carlo=args.n_monte_carlo)

    table = Table(title="定位精度对比")
    table.add_column("指标", style="cyan")
    table.add_column("传统 LS", style="red", justify="right")
    table.add_column("鲁棒 WLS", style="green", justify="right")
    table.add_column("改进", style="bold blue", justify="right")

    for metric_key, metric_label in [("rmse", "RMSE"), ("median", "中位误差"), ("p90", "90分位误差"), ("std", "标准差")]:
        ls_val = results["ls"][metric_key]
        robust_val = results["robust"][metric_key]
        improvement = (ls_val - robust_val) / ls_val * 100
        table.add_row(
            f"{metric_label} (m)",
            f"{ls_val:.4f}",
            f"{robust_val:.4f}",
            f"{improvement:+.1f}%",
        )

    console.print(table)

    # ── Summary ────────────────────────────────────────────────────────────────
    rmse_improvement = (results["ls"]["rmse"] - results["robust"]["rmse"]) / results["ls"]["rmse"] * 100
    console.print()
    console.print(f"[bold]✅ 结论:[/bold] 鲁棒 WLS 相比传统 LS 的 RMSE 提升了 [bold green]{rmse_improvement:.1f}%[/bold green]")
    console.print(f"   恶意锚节点和 NLOS 环境下，l1-norm 惩罚项有效抑制了异常值的影响。")

    # ── Skill Demonstrations ───────────────────────────────────────────────────
    if not args.skip_skills:
        run_skill_demos(scenario, results)

    console.print()
    console.rule("[bold green]演示完成[/bold green]")

    return results


if __name__ == "__main__":
    main()
