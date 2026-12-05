"""系统架构流程图（300 DPI，纯白背景），用于学术海报。

图中包含：
* 双摄输入 -> YOLOv8n 检测 -> ResNet-18 ReID -> 跨视角匹配
  -> 跨视角去重计数 -> Global ID/交易状态机 -> Counter Diff 计费 -> 结算输出；
* 两张浅橙色高亮卡片：“跨视角去重计数”与“Counter Diff 计费”；
* 底部说明 YOLOv8n 内部结构（Backbone / Neck / Head）。

文字规范：
* 白色卡片副标题：深石板灰 #2C3E50，字号略大，Medium 字重；
* 浅橙卡片副标题：深焦糖棕 #7E3500；
* 底部说明： #333333，字号放大，保证海报远看清晰。

用法：
    python tools/plot_architecture.py
    python tools/plot_architecture.py --out assets/poster_charts/fig0_system_architecture.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager, patheffects
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.patheffects import withSimplePatchShadow

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 配色（与海报图表一致）
NAVY = "#1B4F72"
CRIMSON = "#800000"
ORANGE = "#D35400"
SLATE = "#2C3E50"       # 白色卡片副标题：深石板灰
CARAMEL = "#7E3500"     # 浅橙卡片副标题：深焦糖棕
NOTE = "#333333"        # 底部说明
LIGHT_ORANGE = "#FDEBD0"
CARD_EDGE = "#C9D3DD"
GRAY = "#5A5A5A"

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]
FONT_NAMES = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "PingFang SC"]


def setup_chinese_font() -> str:
    """注册中文字体，优先微软雅黑（含粗体），其次 SimHei。"""
    for candidate in FONT_CANDIDATES:
        path = Path(candidate)
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in FONT_NAMES:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            plt.rcParams["figure.facecolor"] = "white"
            plt.rcParams["savefig.facecolor"] = "white"
            return name
    plt.rcParams["axes.unicode_minus"] = False
    return "DejaVu Sans"


def draw_card(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    subtitle: str,
    *,
    title_color: str = NAVY,
    subtitle_color: str = SLATE,
    fill: str = "white",
    edge: str = CARD_EDGE,
    title_size: float = 15.0,
    subtitle_size: float = 12.2,
    subtitle_weight: str = "medium",
) -> None:
    """绘制圆角卡片：阴影 + 标题 + 副标题。"""
    shadow = FancyBboxPatch(
        (x + 0.28, y - 0.35),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=1.1",
        facecolor="#000000",
        edgecolor="none",
        alpha=0.07,
        zorder=1,
    )
    ax.add_patch(shadow)

    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=1.1",
        facecolor=fill,
        edgecolor=edge,
        linewidth=1.7,
        zorder=2,
    )
    box.set_path_effects(
        [withSimplePatchShadow(offset=(1.5, -1.5), shadow_rgbFace="#000000", alpha=0.06)]
    )
    ax.add_patch(box)

    ax.text(
        x + width / 2.0,
        y + height * 0.66,
        title,
        ha="center",
        va="center",
        fontsize=title_size,
        fontweight="bold",
        color=title_color,
        zorder=3,
    )
    subtitle_artist = ax.text(
        x + width / 2.0,
        y + height * 0.30,
        subtitle,
        ha="center",
        va="center",
        fontsize=subtitle_size,
        fontweight="normal",
        color=subtitle_color,
        zorder=3,
        linespacing=1.35,
    )
    if subtitle_weight == "medium":
        # 微软雅黑没有 500 字重字形；用同色细描边模拟 Medium，避免 findfont 警告
        subtitle_artist.set_path_effects(
            [patheffects.withStroke(linewidth=0.42, foreground=subtitle_color)]
        )


def draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    rad: float = 0.0,
    color: str = NAVY,
) -> None:
    """绘制带箭头的连接线。"""
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=19,
        linewidth=2.2,
        color=color,
        shrinkA=4,
        shrinkB=4,
        connectionstyle=f"arc3,rad={rad}",
        zorder=1,
    )
    ax.add_patch(arrow)


def build_architecture(out_path: Path, dpi: int) -> None:
    setup_chinese_font()
    fig = plt.figure(figsize=(16, 11), dpi=dpi)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_facecolor("white")
    ax.axis("off")

    # 标题
    ax.text(
        50,
        96.2,
        "双摄智能零售结算系统架构",
        ha="center",
        va="center",
        fontsize=21,
        fontweight="bold",
        color=NAVY,
    )
    ax.text(
        50,
        92.6,
        "Detection  →  ReID  →  Cross-View Matching  →  Transaction FSM  →  Counter Diff Billing",
        ha="center",
        va="center",
        fontsize=11.5,
        color=GRAY,
    )

    # 第一层：双摄输入
    draw_card(ax, 14, 82, 28, 9.4, "左视角相机 A", "货架顶部 / Top-Left View")
    draw_card(ax, 58, 82, 28, 9.4, "右视角相机 B", "货架底部 / Bottom-Right View")

    # 第二层：检测
    draw_card(
        ax,
        18,
        66.5,
        64,
        10.6,
        "YOLOv8n 商品检测（双路共享权重）",
        "每帧独立推理  ·  输出 bbox / cls_id / confidence",
    )

    # 第三层：ReID + 跨视角匹配
    draw_card(
        ax,
        18,
        49.5,
        64,
        11.6,
        "ResNet-18 ReID + 跨视角匹配",
        "512 维 L2 归一化特征  ·  类别约束  ·  层板空间先验\n"
        "遮挡降权  ·  匈牙利算法一一配对",
    )

    # 第四层：跨视角去重计数（浅橙高亮）
    draw_card(
        ax,
        27,
        33.5,
        46,
        9.8,
        "跨视角去重计数",
        "同一物理商品跨视角只计一次，消除重复计数",
        title_color=CARAMEL,
        subtitle_color=CARAMEL,
        fill=LIGHT_ORANGE,
        edge=ORANGE,
    )

    # 第五层：Global ID + FSM 与 Counter Diff 计费（浅橙高亮）
    draw_card(
        ax,
        11,
        17.8,
        41,
        10.8,
        "Global ID 跟踪 + 交易状态机",
        "IN_SHELF → SUSPECT_TAKEN → TAKEN_OUT / PUT_BACK\n"
        "缺失帧迟滞  ·  重现帧确认",
    )
    draw_card(
        ax,
        58,
        17.8,
        31,
        10.8,
        "Counter Diff 计费",
        "开门 / 关门库存差分\n与事件流交叉校验",
        title_color=CARAMEL,
        subtitle_color=CARAMEL,
        fill=LIGHT_ORANGE,
        edge=ORANGE,
    )

    # 第六层：结算输出
    draw_card(
        ax,
        20,
        4.2,
        60,
        8.6,
        "结算输出",
        "购买清单  ·  放回数量  ·  库存差异标记（has_discrepancy）",
        title_color=CRIMSON,
        edge="#D9B3B3",
    )

    # 连接箭头
    draw_arrow(ax, (28, 82), (39, 77.1), rad=-0.05)
    draw_arrow(ax, (72, 82), (61, 77.1), rad=0.05)
    draw_arrow(ax, (50, 66.5), (50, 61.1))
    draw_arrow(ax, (50, 49.5), (50, 43.3))
    draw_arrow(ax, (50, 33.5), (34, 28.6), rad=-0.08)
    draw_arrow(ax, (52, 23.2), (58, 23.2))
    draw_arrow(ax, (73.5, 17.8), (60, 12.8), rad=0.06)

    # 底部分隔线 + YOLOv8n 内部结构说明
    ax.plot([8, 92], [3.0, 3.0], color="#E3E7EB", linewidth=1.0, zorder=0)
    ax.text(
        50,
        1.45,
        "YOLOv8n 内部结构：Backbone（CSPDarknet + C2f） → Neck（PAN-FPN 多尺度融合） "
        "→ Head（Decoupled Detection Head，输出 bbox / cls / conf）",
        ha="center",
        va="center",
        fontsize=14.0,
        color=NOTE,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white", edgecolor="none", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"[architecture] 已保存 {out_path}（{dpi} DPI）")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成系统架构流程图（300 DPI 纯白背景）")
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "assets/poster_charts/fig0_system_architecture.png"),
        help="输出 PNG 路径",
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    build_architecture(Path(args.out), args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
