"""学术海报高清图表生成脚本（300 DPI，中文自动兼容 SimHei / Microsoft YaHei）。

输出目录：``assets/poster_charts/``
    fig1_training_curves.png       # 训练/验证损失 + mAP 收敛曲线（双子图）
    fig2_dataset_dist.png          # 数据集构成环形图（Donut Chart）
    fig3_ablation_comparison.png   # 真实双视角消融与鲁棒性对比

数据来源：
    * 训练曲线：``outputs/detector/rpc_yolov8n/results.csv``
    * 数据集规模：``datasets/processed/rpc_yolo/prepare_summary.json``，
      ReID 样本数补充自 ``datasets/processed/reid/reid_manifest.json``
    * 消融对比：``outputs/ablation_results.json``（由 tools/eval_ablation.py 实测生成）

配色：
    学术深蓝 #1B4F72 / 湖工大深红 #800000 / 暖橙 #D35400

用法：
    python tools/eval_ablation.py --num-samples 60 --conf 0.4
    python tools/plot_poster_charts.py
    python tools/plot_poster_charts.py --dpi 300 --out-dir assets/poster_charts
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")  # 仅保存图片，使用无界面后端

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# 全局样式
# ---------------------------------------------------------------------------
NAVY = "#1B4F72"       # 学术深蓝
CRIMSON = "#800000"    # 湖工大深红
ORANGE = "#D35400"     # 暖橙
GRAY = "#5A5A5A"
LIGHT_GRAY = "#D5D8DC"

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]
FONT_NAMES = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "PingFang SC"]


def setup_chinese_font() -> str:
    """注册所有可用中文字体，优先 Microsoft YaHei（含粗体），其次 SimHei。

    同时注册 ``msyh.ttc`` 与 ``msyhbd.ttc``，这样标题的 ``fontweight="bold"``
    可以匹配到真正的粗体字形，避免 matplotlib 的 findfont 警告。
    """
    for path in FONT_CANDIDATES:
        font_path = Path(path)
        if font_path.exists():
            font_manager.fontManager.addfont(str(font_path))

    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in FONT_NAMES:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            plt.rcParams["figure.facecolor"] = "white"
            plt.rcParams["axes.facecolor"] = "white"
            plt.rcParams["savefig.facecolor"] = "white"
            return name

    print("[plot] 警告：未找到 SimHei / Microsoft YaHei 等中文字体，中文可能显示为方块")
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["savefig.facecolor"] = "white"
    return "DejaVu Sans"


def style_axes(ax: Axes) -> None:
    """统一坐标轴样式：浅网格、弱化边框。"""
    ax.grid(True, which="major", color=LIGHT_GRAY, linestyle="--", linewidth=0.7, alpha=0.75)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#4A4A4A")
        ax.spines[side].set_linewidth(0.9)
    ax.tick_params(colors="#333333", labelsize=11.5)


def save_figure(fig: Figure, path: Path, dpi: int) -> None:
    """以 300 DPI、白底、紧边界保存。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.16,
        facecolor="white",
        edgecolor="none",
    )
    plt.close(fig)
    size_kb = path.stat().st_size / 1024.0
    print(f"[plot] 已保存 {path}（{size_kb:.0f} KB，{dpi} DPI）")


# ---------------------------------------------------------------------------
# 图 1：训练曲线
# ---------------------------------------------------------------------------
def read_results(csv_path: Path) -> dict[str, np.ndarray]:
    """读取 ultralytics 的 results.csv，返回数值列。"""
    if not csv_path.exists():
        raise FileNotFoundError(f"未找到训练日志：{csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))
    if not rows:
        raise RuntimeError(f"训练日志为空：{csv_path}")

    columns = set(rows[0].keys())
    required = [
        "epoch",
        "train/box_loss",
        "train/cls_loss",
        "val/box_loss",
        "val/cls_loss",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
    ]
    missing = [name for name in required if name not in columns]
    if missing:
        raise KeyError(f"{csv_path} 缺少列：{missing}\n实际列：{sorted(columns)}")
    return {name: np.asarray([float(row[name]) for row in rows], dtype=np.float64) for name in required}


def _curve_pixels(ax: Axes, x: np.ndarray, series: Sequence[np.ndarray]) -> np.ndarray:
    """把曲线上的点批量转换到画布像素坐标。"""
    points = []
    for y in series:
        points.append(ax.transData.transform(np.column_stack([x, y])))
    return np.vstack(points)


def annotate_peak(
    fig: Figure,
    ax: Axes,
    x: np.ndarray,
    series: Sequence[np.ndarray],
    peak: tuple[float, float],
    text: str,
    color: str,
    fontsize: float = 11.5,
    preferred_axes: tuple[float, float] | None = None,
) -> None:
    """在峰值处标注文字，自动挑选一个“文字框与直线箭头都不碰曲线”的位置。

    ``preferred_axes`` 是优先尝试的轴分数坐标；若该位置会让文字框或
    峰值直线箭头穿过任一曲线，则自动换到其他候选空白位置。
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_box = ax.get_window_extent(renderer)
    curve_points = _curve_pixels(ax, x, series)
    curve_polylines = [_curve_pixels(ax, x, [values]) for values in series]
    peak_pixel = ax.transData.transform(peak)
    legend = ax.get_legend()
    legend_box = legend.get_window_extent(renderer) if legend is not None else None

    def crosses_polyline(polyline: np.ndarray, start: np.ndarray, end: np.ndarray) -> bool:
        """判断线段 start->end 是否与折线真正相交（只接触端点不算穿过）。"""
        if len(polyline) < 2:
            return False
        p, q = polyline[:-1], polyline[1:]
        direction = end - start
        o1 = (p[:, 0] - start[0]) * direction[1] - (p[:, 1] - start[1]) * direction[0]
        o2 = (q[:, 0] - start[0]) * direction[1] - (q[:, 1] - start[1]) * direction[0]
        o3 = (start[0] - p[:, 0]) * (q[:, 1] - p[:, 1]) - (start[1] - p[:, 1]) * (q[:, 0] - p[:, 0])
        o4 = (end[0] - p[:, 0]) * (q[:, 1] - p[:, 1]) - (end[1] - p[:, 1]) * (q[:, 0] - p[:, 0])
        return bool(np.any((o1 * o2 < 0.0) & (o3 * o4 < 0.0)))

    def draw_annotation(xytext: tuple[float, float], textcoords: str, ha: str, va: str) -> Any:
        return ax.annotate(
            text,
            xy=peak,
            xytext=xytext,
            textcoords=textcoords,
            ha=ha,
            va=va,
            fontsize=fontsize,
            color="#222222",
            zorder=8,
            bbox=dict(
                boxstyle="round,pad=0.38",
                facecolor="white",
                edgecolor=color,
                linewidth=1.2,
                alpha=0.92,
            ),
            arrowprops=dict(
                arrowstyle="-|>",
                color=color,
                linewidth=1.15,
                shrinkA=3,
                shrinkB=5,
            ),
        )

    def is_clear(annotation: Any) -> bool:
        """文字框在坐标轴内，不压曲线/图例，且中心到峰值的直线不穿曲线。"""
        fig.canvas.draw()
        bbox_patch = annotation.get_bbox_patch()
        extent = (
            bbox_patch.get_window_extent(renderer)
            if bbox_patch is not None
            else annotation.get_window_extent(renderer)
        )
        box = extent.expanded(1.06, 1.12)
        inside = (
            box.x0 >= axes_box.x0 + 4
            and box.y0 >= axes_box.y0 + 4
            and box.x1 <= axes_box.x1 - 4
            and box.y1 <= axes_box.y1 - 4
        )
        if not inside:
            return False
        hit_curve = bool(
            np.any(
                (curve_points[:, 0] >= box.x0 - 2)
                & (curve_points[:, 0] <= box.x1 + 2)
                & (curve_points[:, 1] >= box.y0 - 2)
                & (curve_points[:, 1] <= box.y1 + 2)
            )
        )
        if hit_curve:
            return False
        if legend_box is not None and box.overlaps(legend_box):
            return False

        # 直线箭头从文字框中心指向峰值；只要与任一曲线真正相交就换位置
        center = np.array([(box.x0 + box.x1) / 2.0, (box.y0 + box.y1) / 2.0])
        if any(crosses_polyline(polyline, center, peak_pixel) for polyline in curve_polylines):
            return False
        return True

    trials: list[tuple[tuple[float, float], str, str, str]] = []
    if preferred_axes is not None:
        trials.append((preferred_axes, "axes fraction", "center", "center"))
    trials.extend(((pos[0], pos[1]), "offset points", pos[2], pos[3]) for pos in [
        (-18, 28, "right", "bottom"),
        (-18, -28, "right", "top"),
        (-230, 56, "right", "bottom"),
        (-230, -60, "right", "top"),
        (-430, 18, "right", "center"),
        (-430, -40, "right", "top"),
        (-110, 110, "right", "bottom"),
        (18, 34, "left", "bottom"),
        (18, -34, "left", "top"),
    ])
    trials.extend(((pos[0], pos[1]), "axes fraction", pos[2], pos[3]) for pos in [
        (0.34, 0.965, "left", "top"),
        (0.50, 0.965, "left", "top"),
        (0.34, 0.72, "left", "top"),
        (0.52, 0.66, "left", "top"),
        (0.60, 0.32, "left", "top"),
    ])

    for xytext, textcoords, ha, va in trials:
        annotation = draw_annotation(xytext, textcoords, ha, va)
        clear = is_clear(annotation)
        annotation.remove()
        if clear:
            draw_annotation(xytext, textcoords, ha, va)
            return

    # 所有候选都不理想时，退到坐标轴左上角（该区域通常没有曲线）
    draw_annotation((0.035, 0.965), "axes fraction", "left", "top")


def plot_training_curves(results: dict[str, np.ndarray], out_path: Path, dpi: int) -> None:
    epochs = results["epoch"]
    fig, (ax_loss, ax_map) = plt.subplots(1, 2, figsize=(14.0, 5.6))
    fig.patch.set_facecolor("white")
    ax_loss.set_facecolor("white")
    ax_map.set_facecolor("white")

    # 左图：训练 / 验证损失
    ax_loss.plot(epochs, results["train/box_loss"], color=NAVY, linewidth=2.3, label="训练 box_loss")
    ax_loss.plot(
        epochs, results["val/box_loss"], color=NAVY, linewidth=1.8, linestyle="--", alpha=0.72, label="验证 box_loss"
    )
    ax_loss.plot(epochs, results["train/cls_loss"], color=ORANGE, linewidth=2.3, label="训练 cls_loss")
    ax_loss.plot(
        epochs, results["val/cls_loss"], color=ORANGE, linewidth=1.8, linestyle="--", alpha=0.72, label="验证 cls_loss"
    )
    ax_loss.set_xlabel("训练轮次 Epoch", fontsize=13, color="#222222")
    ax_loss.set_ylabel("损失值 Loss", fontsize=13, color="#222222")
    ax_loss.set_title("训练 / 验证损失收敛", fontsize=15, fontweight="bold", color=NAVY, pad=10)
    ax_loss.legend(
        loc="upper right",
        ncol=2,
        fontsize=10.5,
        frameon=True,
        framealpha=0.92,
        edgecolor=LIGHT_GRAY,
    )
    style_axes(ax_loss)

    # 右图：检测精度（纯白背景，不使用填充色，保持与左图统一）
    map50 = results["metrics/mAP50(B)"]
    map5095 = results["metrics/mAP50-95(B)"]
    ax_map.plot(epochs, map50, color=NAVY, linewidth=2.6, label="mAP@0.5")
    ax_map.plot(epochs, map5095, color=ORANGE, linewidth=2.3, label="mAP@0.5:0.95")
    ax_map.set_xlabel("训练轮次 Epoch", fontsize=13, color="#222222")
    ax_map.set_ylabel("mAP", fontsize=13, color="#222222")
    ax_map.set_ylim(0.0, 1.0)
    ax_map.set_title("检测精度曲线", fontsize=15, fontweight="bold", color=NAVY, pad=10)
    ax_map.legend(
        loc="lower right",
        fontsize=11,
        frameon=True,
        framealpha=0.92,
        edgecolor=LIGHT_GRAY,
    )
    style_axes(ax_map)

    best_index = int(np.argmax(map50))
    best_epoch = float(epochs[best_index])
    best_map50 = float(map50[best_index])
    ax_map.scatter(
        [best_epoch],
        [best_map50],
        s=95,
        facecolor=CRIMSON,
        edgecolor="white",
        linewidth=1.6,
        zorder=7,
    )
    # 放在两条曲线之间的白色空隙，直线箭头向上指向峰值，且不穿过蓝线/橙线
    annotate_peak(
        fig,
        ax_map,
        epochs,
        [map50, map5095],
        (best_epoch, best_map50),
        f"最佳 mAP@0.5\n= {best_map50:.3f}（第 {int(best_epoch)} 轮）",
        CRIMSON,
        fontsize=10,
        preferred_axes=(0.84, 0.755),
    )

    fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.13, wspace=0.24)
    save_figure(fig, out_path, dpi)


# ---------------------------------------------------------------------------
# 图 2：数据集规模
# ---------------------------------------------------------------------------
def load_dataset_sizes(summary_path: Path, manifest_path: Path, reid_override: int | None) -> dict[str, int]:
    if not summary_path.exists():
        raise FileNotFoundError(f"未找到数据准备摘要：{summary_path}")
    with summary_path.open("r", encoding="utf-8") as fp:
        summary = json.load(fp)

    reid_samples = reid_override
    if reid_samples is None:
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"未找到 ReID 清单：{manifest_path}\n"
                "请先运行 tools/prepare_data.py --task reid，或用 --reid-samples 指定样本数。"
            )
        with manifest_path.open("r", encoding="utf-8") as fp:
            manifest = json.load(fp)
        reid_samples = int(manifest.get("meta", {}).get("num_records", 0))

    return {
        "训练集合成图": int(summary.get("synthetic_images", 0)),
        "真实场景训练集": int(summary.get("real_train_images", 0)),
        "检测验证集": int(summary.get("real_val_images", 0)),
        "ReID 跨视角样本": int(reid_samples),
    }


def plot_dataset_distribution(sizes: dict[str, int], out_path: Path, dpi: int) -> None:
    """环形图：ReID 跨视角样本 / 训练集合成图 / 检测验证集 / 真实场景训练集。"""
    labels = ["ReID 跨视角样本", "训练集合成图", "检测验证集", "真实场景训练集"]
    values = [sizes[label] for label in labels]
    total = sum(values)
    colors = [NAVY, ORANGE, CRIMSON, "#7FA6C4"]

    fig, ax = plt.subplots(figsize=(12.8, 8.4))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    wedges, _ = ax.pie(
        values,
        colors=colors,
        startangle=90,
        counterclock=False,
        wedgeprops=dict(width=0.42, edgecolor="white", linewidth=3.2),
    )

    # 外侧引导线标注：类别名称 + 张数 + 百分比
    anchors = {
        "ReID 跨视角样本": ((1.32, -0.62), "left"),
        "训练集合成图": ((-1.34, 0.92), "right"),
        "检测验证集": ((-1.48, 0.05), "right"),
        "真实场景训练集": ((1.12, 1.06), "left"),
    }
    for wedge, label, value in zip(wedges, labels, values):
        angle = math.radians((wedge.theta1 + wedge.theta2) / 2.0)
        anchor, alignment = anchors[label]
        ax.annotate(
            f"{label}\n{value:,} 张 · {value / total:.1%}",
            xy=(math.cos(angle) * 0.98, math.sin(angle) * 0.98),
            xytext=anchor,
            textcoords="data",
            ha=alignment,
            va="center",
            fontsize=11.4,
            color="#222222",
            linespacing=1.35,
            arrowprops=dict(arrowstyle="-", color="#9AA4AD", linewidth=1.0, shrinkA=2, shrinkB=4),
            zorder=5,
        )

    # 中心文案
    ax.text(0.0, 0.13, "总计", ha="center", va="center", fontsize=12.5, color=GRAY)
    ax.text(0.0, -0.07, f"{total:,}", ha="center", va="center", fontsize=22, fontweight="bold", color=NAVY)
    ax.text(0.0, -0.30, "样本", ha="center", va="center", fontsize=12, color=GRAY)

    ax.set_title("数据集规模构成", fontsize=17, fontweight="bold", color=NAVY, pad=16)
    ax.set_xlim(-1.85, 2.0)
    ax.set_ylim(-1.35, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.03)
    save_figure(fig, out_path, dpi)


# ---------------------------------------------------------------------------
# 图 3：消融与鲁棒性（读取真实评估结果）
# ---------------------------------------------------------------------------
def load_ablation_results(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"未找到消融结果：{path}\n请先运行：python tools/eval_ablation.py --num-samples 60 --conf 0.4"
        )
    with path.open("r", encoding="utf-8") as fp:
        payload = json.load(fp)
    for condition in ("normal", "occlusion"):
        if condition not in payload.get("summary", {}):
            raise KeyError(f"{path} 缺少 summary.{condition}")
    return payload


def plot_ablation(results: dict[str, Any], out_path: Path, dpi: int) -> None:
    summary = results["summary"]
    meta = results.get("meta", {})
    keys = ["single_a", "single_b", "naive_sum", "ours"]
    methods = [
        summary["normal"]["strategies"][key].get("display_name", key) for key in keys
    ]

    def percentages(condition: str) -> list[float]:
        strategies = summary[condition]["strategies"]
        output: list[float] = []
        for key in keys:
            item = strategies[key]
            value = item.get("class_exact_accuracy", item.get("exact_accuracy", 0.0))
            output.append(float(value) * 100.0)
        return output

    values_by_condition = {
        "normal": percentages("normal"),
        "occlusion": percentages("occlusion"),
    }

    method_colors = [NAVY, "#4F7A9B", ORANGE, CRIMSON]
    method_alphas = [0.55, 0.9, 1.0, 1.0]

    scenarios = ["正常场景", "手部遮挡场景"]
    x = np.arange(len(scenarios))
    width = 0.19
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2.0) * width

    fig, ax = plt.subplots(figsize=(13.2, 6.4))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for method_index, method in enumerate(methods):
        heights = [values_by_condition[condition][method_index] for condition in ("normal", "occlusion")]
        bars = ax.bar(
            x + offsets[method_index],
            heights,
            width=width,
            color=method_colors[method_index],
            alpha=method_alphas[method_index],
            edgecolor="white",
            linewidth=1.1,
            zorder=3,
            label=method,
        )
        is_ours = method_index == len(methods) - 1
        for bar, height in zip(bars, heights):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.0,
                f"{height:.1f}%",
                ha="center",
                va="bottom",
                fontsize=11.5 if is_ours else 10.5,
                fontweight="bold" if is_ours else "normal",
                color=CRIMSON if is_ours else "#333333",
                zorder=5,
            )

    max_value = max(max(values_by_condition["normal"]), max(values_by_condition["occlusion"]))
    y_limit = max(20, int(math.ceil(max_value * 1.25 / 10.0) * 10))
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=13.5, color="#222222")
    ax.set_ylabel("商品计数精确匹配率（%）", fontsize=13, color="#222222")
    ax.set_ylim(0, y_limit)
    ax.set_yticks(np.arange(0, y_limit + 1, 20))
    num_samples = meta.get("num_samples", "?")
    ax.set_title(f"消融与鲁棒性对比（{num_samples} 组真实双视角样本）", fontsize=16, fontweight="bold", color=NAVY, pad=46)
    style_axes(ax)

    handles = [
        Patch(facecolor=method_colors[i], alpha=method_alphas[i], edgecolor="white", label=methods[i])
        for i in range(len(methods))
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.005),
        ncol=4,
        fontsize=10.3,
        frameon=False,
        handlelength=1.5,
        columnspacing=1.6,
    )

    fig.subplots_adjust(left=0.08, right=0.985, top=0.80, bottom=0.12)
    save_figure(fig, out_path, dpi)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成学术海报高清图表（300 DPI）")
    parser.add_argument(
        "--results", default=str(PROJECT_ROOT / "outputs/detector/rpc_yolov8n/results.csv"), help="训练日志 CSV"
    )
    parser.add_argument(
        "--summary", default=str(PROJECT_ROOT / "datasets/processed/rpc_yolo/prepare_summary.json"), help="数据准备摘要"
    )
    parser.add_argument(
        "--manifest", default=str(PROJECT_ROOT / "datasets/processed/reid/reid_manifest.json"), help="ReID 清单"
    )
    parser.add_argument("--reid-samples", type=int, default=None, help="覆盖 ReID 样本数（清单缺失时使用）")
    parser.add_argument(
        "--ablation",
        default=str(PROJECT_ROOT / "outputs/ablation_results.json"),
        help="tools/eval_ablation.py 生成的真实消融结果",
    )
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "assets/poster_charts"))
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    font_name = setup_chinese_font()
    print(f"[plot] 中文字体：{font_name}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = read_results(Path(args.results))
    sizes = load_dataset_sizes(Path(args.summary), Path(args.manifest), args.reid_samples)
    ablation = load_ablation_results(Path(args.ablation))
    print(f"[plot] 数据集规模：{sizes}")
    print(
        f"[plot] 消融样本数：{ablation.get('meta', {}).get('num_samples', '?')}，"
        f"指标：{ablation.get('meta', {}).get('primary_metric', 'class_exact_accuracy')}"
    )

    plot_training_curves(results, out_dir / "fig1_training_curves.png", args.dpi)
    plot_dataset_distribution(sizes, out_dir / "fig2_dataset_dist.png", args.dpi)
    plot_ablation(ablation, out_dir / "fig3_ablation_comparison.png", args.dpi)

    print(f"[plot] 全部完成 -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
