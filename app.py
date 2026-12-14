"""DualCam-SmartRetail-Vision — Streamlit 交互式可视化与自选商品结算平台。

启动方式：
    streamlit run app.py
"""

from __future__ import annotations

import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import AppConfig, describe_device, load_app_config
from core.cross_view_matcher import CrossViewMatcher, DetectionItem
from core.interactive_session import (
    FrameSnapshot,
    InteractiveRetailSession,
    ShelfItemInfo,
    export_snapshots_gif,
    render_dual_view_canvas,
    run_custom_scenario_simulation,
)
from core.sku_catalog import Receipt, SKUCatalog
from core.transaction_fsm import DoorState, ItemTradeState, TransactionFSM
from main import (
    GlobalTracker,
    _build_objects,
    _make_right_view,
    _resize_max_side,
)
from models.detector import YOLODetector
from models.reid_extractor import ReIDExtractor

ASSETS_DIR = PROJECT_ROOT / "assets"
SAMPLE_DIR = ASSETS_DIR / "sample_shelves"
POSTER_CHARTS_DIR = ASSETS_DIR / "poster_charts"

STATE_BADGE: dict[ItemTradeState, tuple[str, str]] = {
    ItemTradeState.IN_SHELF: ("在架", "#2e7d32"),
    ItemTradeState.SUSPECT_TAKEN: ("疑似拿取", "#ed6c02"),
    ItemTradeState.TAKEN_OUT: ("已拿走", "#c62828"),
    ItemTradeState.PUT_BACK: ("已放回", "#1565c0"),
}


st.set_page_config(
    page_title="DualCam SmartRetail Vision",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    .status-pill {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        color: white;
    }
    .receipt-box {
        border: 1px dashed #6b7280;
        border-radius: 10px;
        padding: 14px 16px;
        background: rgba(128, 128, 128, 0.06);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="正在加载 YOLOv8 检测模型与 ResNet-18 ReID 模型...")
def load_models(conf_thres: float, iou_thres: float) -> tuple[AppConfig, YOLODetector, ReIDExtractor, SKUCatalog]:
    config = load_app_config()
    detector = YOLODetector.from_config(config, conf_thres=conf_thres, iou_thres=iou_thres)
    extractor = ReIDExtractor.from_config(config)
    catalog = SKUCatalog.from_models(detector, extractor)
    return config, detector, extractor, catalog


def list_sample_images() -> list[Path]:
    candidates: list[Path] = []
    if SAMPLE_DIR.exists():
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            candidates.extend(sorted(SAMPLE_DIR.glob(ext)))
    # 若本地存在 RPC val2019 数据集，也顺带提供前 8 张供快速切换
    rpc_val = PROJECT_ROOT / "datasets" / "RPC_raw" / "val2019"
    if rpc_val.exists():
        candidates.extend(sorted(rpc_val.glob("*.jpg"))[:8])
    return candidates


def decode_uploaded_image(uploaded_file: Any) -> np.ndarray | None:
    if uploaded_file is None:
        return None
    raw = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    return img


def render_markdown_table(rows: list[dict[str, Any]]) -> None:
    """使用原生 Markdown 表格渲染结构化数据，避免依赖 pyarrow。"""
    if not rows:
        return
    headers = list(rows[0].keys())
    header_line = "| " + " | ".join(str(h) for h in headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    body_lines = [
        "| " + " | ".join(str(row.get(h, "")).replace("|", "\\|") for h in headers) + " |"
        for row in rows
    ]
    st.markdown("\n".join([header_line, sep_line, *body_lines]))


def render_receipt_panel(receipt: Receipt) -> None:
    st.markdown('<div class="receipt-box">', unsafe_allow_html=True)
    st.markdown(f"#### 🧾 智能零售电子小票 `{receipt.order_id}`")
    st.caption(f"结算时间：{receipt.timestamp}")

    if receipt.items:
        rows = [
            {
                "SKU ID": item.cls_id,
                "商品名称": item.display_name,
                "单价 (¥)": f"{item.unit_price:.2f}",
                "数量": item.count,
                "小计 (¥)": f"{item.subtotal:.2f}",
            }
            for item in receipt.items
        ]
        render_markdown_table(rows)
    else:
        st.info("本轮购物未产生扣费商品（所有拿取商品均已放回或未拿取）。")

    c1, c2, c3 = st.columns(3)
    c1.metric("实付总额", f"¥ {receipt.total_amount:.2f}")
    c2.metric("购买件数", f"{receipt.total_count} 件")
    c3.metric("放回次数", f"{receipt.put_back_count} 次")

    if receipt.has_discrepancy:
        st.warning("库存差分交叉校验：存在差异（事件流统计与开关门库存差分不完全一致），建议人工复核。")
    else:
        st.success("库存差分交叉校验：完全一致（事件流统计 == 开关门库存差分）。")

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "下载 JSON 小票",
        data=receipt.to_json().encode("utf-8"),
        file_name=f"{receipt.order_id}.json",
        mime="application/json",
        use_container_width=True,
    )
    dl2.download_button(
        "下载 CSV 明细",
        data=receipt.to_csv().encode("utf-8-sig"),
        file_name=f"{receipt.order_id}.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)


def init_new_session(
    image_bgr: np.ndarray,
    source_key: str,
    detector: YOLODetector,
    extractor: ReIDExtractor,
    catalog: SKUCatalog,
    max_match_cost: float,
    missing_frames: int,
    reappear_frames: int,
    max_side: int,
) -> InteractiveRetailSession:
    config = load_app_config()
    matcher = CrossViewMatcher(
        w_feat=config.matching.w_feat,
        w_cls=config.matching.w_cls,
        w_spatial=config.matching.w_spatial,
        max_match_cost=max_match_cost,
        occ_iou_thresh=config.matching.occ_iou_thresh,
        occ_weight_factor=config.matching.occ_weight_factor,
        row_bands=[tuple(b) for b in config.matching.row_bands],
    )
    fsm = TransactionFSM(
        missing_frames_thresh=missing_frames,
        reappear_frames_thresh=reappear_frames,
    )
    session = InteractiveRetailSession(
        base_left_bgr=image_bgr,
        detector=detector,
        extractor=extractor,
        matcher=matcher,
        fsm=fsm,
        catalog=catalog,
        max_side=max_side,
    )
    st.session_state["retail_session"] = session
    st.session_state["session_source_key"] = source_key
    st.session_state.pop("scenario_snapshots", None)
    st.session_state.pop("scenario_receipt", None)
    st.session_state.pop("scenario_gif", None)
    return session


def main() -> None:
    st.title("🛒 DualCam-SmartRetail-Vision 智能零售双视角可视化平台")
    st.caption(
        "基于 YOLOv8n 商品检测 + ResNet-18 ReID + 跨视角匈牙利匹配去重 + 交易状态机的交互式零售结算系统"
    )

    # ------------------------------------------------------------------ 侧边栏
    with st.sidebar:
        st.header("⚙️ 系统控制中心")

        st.subheader("1. 货架图像源")
        sample_paths = list_sample_images()
        source_mode = st.radio(
            "选择输入方式",
            options=["内置示例货架图", "上传本地货架图"],
            index=0 if sample_paths else 1,
            horizontal=True,
        )

        selected_image_bgr: np.ndarray | None = None
        source_key = ""

        if source_mode == "内置示例货架图":
            if sample_paths:
                chosen_path = st.selectbox(
                    "选择示例货架图",
                    options=sample_paths,
                    format_func=lambda p: p.name,
                )
                selected_image_bgr = cv2.imread(str(chosen_path))
                source_key = f"sample:{chosen_path.name}"
            else:
                st.warning("未检测到内置示例图，请切换至“上传本地货架图”。")
        else:
            uploaded = st.file_uploader(
                "上传商品货架图（JPG / PNG / WEBP）",
                type=["jpg", "jpeg", "png", "webp"],
            )
            if uploaded is not None:
                selected_image_bgr = decode_uploaded_image(uploaded)
                source_key = f"upload:{uploaded.name}:{uploaded.size}"

        st.divider()
        st.subheader("2. 算法参数调节")
        conf_thres = st.slider("YOLOv8 检测置信度 (conf)", 0.15, 0.85, 0.35, 0.05)
        iou_thres = st.slider("NMS IoU 阈值", 0.20, 0.80, 0.45, 0.05)
        max_match_cost = st.slider("跨视角最大匹配代价", 0.20, 0.90, 0.55, 0.05)
        missing_frames = st.slider("确认拿走防抖帧数", 3, 24, 10, 1)
        reappear_frames = st.slider("确认放回防抖帧数", 2, 16, 5, 1)
        max_side = st.select_slider("推理最长边分辨率", options=[640, 800, 960, 1280], value=960)

        st.divider()
        st.subheader("3. 可视化图层")
        show_match_lines = st.checkbox("显示跨视角匹配连线", value=True)
        show_unmatched = st.checkbox("显示单视角未匹配目标 [1V]", value=True)

        reinit_clicked = st.button("🔄 应用参数并重新开门盘点", type="primary", use_container_width=True)

    # ------------------------------------------------------------------ 检查权重并加载模型
    base_cfg = load_app_config()
    missing_weights: list[str] = []
    if not base_cfg.paths.detector_weights.exists():
        missing_weights.append(f"检测权重：`{base_cfg.paths.detector_weights}`")
    if not base_cfg.paths.reid_ckpt.exists():
        missing_weights.append(f"ReID 权重：`{base_cfg.paths.reid_ckpt}`")

    if missing_weights:
        st.error(
            "缺少模型权重文件，请先从 GitHub Release (tag `1.0`) 下载并放到对应目录：\n\n- "
            + "\n- ".join(missing_weights)
        )
        st.stop()

    try:
        config, detector, extractor, catalog = load_models(conf_thres, iou_thres)
    except Exception as exc:
        st.error(f"模型加载失败：{exc}")
        st.stop()

    with st.sidebar:
        st.caption(f"运行设备：{describe_device(config.detection.device)}")

    # ------------------------------------------------------------------ 初始化或获取当前会话
    param_sig = f"{source_key}|{conf_thres:.2f}|{iou_thres:.2f}|{max_match_cost:.2f}|{missing_frames}|{reappear_frames}|{max_side}"
    session: InteractiveRetailSession | None = st.session_state.get("retail_session")
    prev_sig = st.session_state.get("session_source_key")

    if selected_image_bgr is not None and (session is None or prev_sig != param_sig or reinit_clicked):
        with st.spinner("正在执行双视角 YOLOv8 检测 + ReID 特征提取 + 匈牙利匹配盘点..."):
            session = init_new_session(
                selected_image_bgr,
                param_sig,
                detector,
                extractor,
                catalog,
                max_match_cost=max_match_cost,
                missing_frames=missing_frames,
                reappear_frames=reappear_frames,
                max_side=max_side,
            )

    # ------------------------------------------------------------------ 顶部 KPI 概览
    if session is not None:
        cart_items, est_total = session.estimate_cart()
        in_shelf_cnt = sum(
            1
            for it in session.shelf_items.values()
            if it.state in {ItemTradeState.IN_SHELF, ItemTradeState.PUT_BACK, ItemTradeState.SUSPECT_TAKEN}
        )
        put_back_cnt = sum(1 for it in session.shelf_items.values() if it.state == ItemTradeState.PUT_BACK)
        door_label = "🟢 OPEN（购物中）" if session.fsm.door_state == DoorState.OPEN else "🔴 CLOSED（已结算）"

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("柜门状态", door_label)
        k2.metric("初始盘点库存", f"{len(session.shelf_items)} 件")
        k3.metric("当前在架商品", f"{in_shelf_cnt} 件")
        k4.metric("已拿取 / 已放回", f"{len(cart_items)} / {put_back_cnt}")
        k5.metric("预计结算金额", f"¥ {est_total:.2f}")

    # ------------------------------------------------------------------ 主功能 Tabs
    tab_shop, tab_scenario, tab_video, tab_arch = st.tabs(
        [
            "🛍️ 交互式自选商品购物台",
            "🎬 自定义剧本推演与回放",
            "📹 双视角视频流检测",
            "📊 系统架构与消融实验",
        ]
    )

    # ================================================================== Tab 1
    with tab_shop:
        if session is None:
            st.info("请在左侧边栏选择内置示例货架图，或上传一张商品货架照片开始体验。")
        else:
            # 类别/Global ID 高亮筛选
            all_items = list(session.shelf_items.values())
            filter_col1, filter_col2 = st.columns([2, 2])
            with filter_col1:
                unique_skus = sorted({it.cls_id: it.sku.display_name for it in all_items}.items())
                hl_skus = st.multiselect(
                    "按商品类别聚焦高亮（留空显示全部）",
                    options=[cid for cid, _ in unique_skus],
                    format_func=lambda cid: dict(unique_skus)[cid],
                )
            with filter_col2:
                hl_gids = st.multiselect(
                    "按 Global ID 聚焦高亮（留空显示全部）",
                    options=[it.global_id for it in all_items],
                    format_func=lambda g: f"#{g} {session.shelf_items[g].sku.display_name}",
                )

            snap = session.latest_snapshot
            canvas_rgb = render_dual_view_canvas(
                snap,
                catalog,
                show_match_lines=show_match_lines,
                highlight_cls_ids=set(hl_skus) if hl_skus else None,
                highlight_gids=set(hl_gids) if hl_gids else None,
                show_unmatched=show_unmatched,
                target_height=520,
            )
            st.image(canvas_rgb, caption=f"最新双视角画面 — {snap.action_note}", use_container_width=True)

            # 快捷批量控制栏
            door_is_open = session.fsm.door_state == DoorState.OPEN
            op1, op2, op3 = st.columns([2, 2, 1.4])
            with op1:
                in_shelf_gids = [
                    it.global_id
                    for it in all_items
                    if it.state in {ItemTradeState.IN_SHELF, ItemTradeState.PUT_BACK}
                ]
                batch_take = st.multiselect(
                    "批量选择要拿走的商品",
                    options=in_shelf_gids,
                    format_func=lambda g: f"#{g} {session.shelf_items[g].sku.display_name} (¥{session.shelf_items[g].sku.unit_price:.1f})",
                    disabled=not door_is_open,
                )
                if st.button("✋ 拿走所选商品", disabled=(not door_is_open or not batch_take), use_container_width=True):
                    with st.spinner("正在擦除目标并运行双视角检测 + ReID + 状态机更新..."):
                        session.apply_item_action(batch_take, "take")
                    st.rerun()

            with op2:
                taken_gids = [it.global_id for it in all_items if it.state == ItemTradeState.TAKEN_OUT]
                batch_put = st.multiselect(
                    "批量选择要放回的商品",
                    options=taken_gids,
                    format_func=lambda g: f"#{g} {session.shelf_items[g].sku.display_name} (¥{session.shelf_items[g].sku.unit_price:.1f})",
                    disabled=not door_is_open,
                )
                if st.button("↩️ 放回所选商品", disabled=(not door_is_open or not batch_put), use_container_width=True):
                    with st.spinner("正在恢复商品并运行双视角检测 + ReID + 状态机更新..."):
                        session.apply_item_action(batch_put, "put_back")
                    st.rerun()

            with op3:
                st.write("")
                st.write("")
                if door_is_open:
                    if st.button("✅ 关门并自动结算", type="primary", use_container_width=True):
                        session.close_and_settle()
                        st.rerun()
                else:
                    if st.button("🔓 重新开门开始新购物", type="primary", use_container_width=True):
                        init_new_session(
                            selected_image_bgr,
                            param_sig,
                            detector,
                            extractor,
                            catalog,
                            max_match_cost=max_match_cost,
                            missing_frames=missing_frames,
                            reappear_frames=reappear_frames,
                            max_side=max_side,
                        )
                        st.rerun()

            st.divider()
            left_col, right_col = st.columns([1.65, 1.0])

            # 左侧：可视化商品卡片网格（每个商品可一键点击拿走/放回）
            with left_col:
                st.subheader(f"📦 货架商品明细（共识别 {len(all_items)} 件，点击即可拿走/放回）")
                if not all_items:
                    st.warning("当前置信度下未检测到商品，请在侧边栏适当调低 `conf` 阈值。")
                else:
                    cols_per_row = 3
                    for row_start in range(0, len(all_items), cols_per_row):
                        row_items = all_items[row_start : row_start + cols_per_row]
                        cols = st.columns(cols_per_row)
                        for col, item in zip(cols, row_items):
                            with col:
                                with st.container(border=True):
                                    if item.crop_rgb is not None:
                                        st.image(item.crop_rgb, use_container_width=True)
                                    badge_text, badge_color = STATE_BADGE.get(item.state, ("未知", "#6b7280"))
                                    view_tag = "双视角融合" if item.matched_both else "单视角可见"
                                    st.markdown(
                                        f"**#{item.global_id} {item.sku.display_name}**  \n"
                                        f"¥{item.sku.unit_price:.2f} · 置信度 `{item.conf:.2f}` · {view_tag}  \n"
                                        f'<span class="status-pill" style="background:{badge_color};">{badge_text}</span>',
                                        unsafe_allow_html=True,
                                    )
                                    if item.state == ItemTradeState.TAKEN_OUT:
                                        if st.button(
                                            "↩️ 放回货架",
                                            key=f"btn_put_{item.global_id}",
                                            disabled=not door_is_open,
                                            use_container_width=True,
                                        ):
                                            with st.spinner(f"正在放回 #{item.global_id}..."):
                                                session.apply_item_action([item.global_id], "put_back")
                                            st.rerun()
                                    else:
                                        if st.button(
                                            "✋ 拿走商品",
                                            key=f"btn_take_{item.global_id}",
                                            disabled=not door_is_open,
                                            use_container_width=True,
                                        ):
                                            with st.spinner(f"正在拿走 #{item.global_id}..."):
                                                session.apply_item_action([item.global_id], "take")
                                            st.rerun()

            # 右侧：实时购物车 / 结算小票 + 操作与状态机日志
            with right_col:
                if session.receipt is not None:
                    render_receipt_panel(session.receipt)
                else:
                    st.subheader("🛒 实时待结算清单")
                    cart_items, est_total = session.estimate_cart()
                    if cart_items:
                        cart_rows = [
                            {
                                "ID": f"#{it.global_id}",
                                "商品": it.sku.display_name,
                                "单价 (¥)": f"{it.sku.unit_price:.2f}",
                            }
                            for it, _ in cart_items
                        ]
                        render_markdown_table(cart_rows)
                        st.info(f"当前已拿取 {len(cart_items)} 件，预计结算 **¥ {est_total:.2f}**。点击上方“关门并自动结算”生成电子小票。")
                    else:
                        st.caption("尚未拿走任何商品，请从左侧货架点击“拿走商品”进行体验。")

                st.subheader("📜 交易状态机事件流")
                if session.fsm.events:
                    ev_rows = []
                    for ev in reversed(session.fsm.events):
                        ev_type = str(ev.get("type", ""))
                        gid = ev.get("global_id", "-")
                        cid = ev.get("cls_id")
                        sku_label = catalog.get(int(cid)).display_name if cid is not None else "-"
                        ev_rows.append(
                            {
                                "帧号": ev.get("frame", 0),
                                "事件": ev_type,
                                "Global ID": f"#{gid}" if gid != "-" else "-",
                                "商品": sku_label,
                            }
                        )
                    render_markdown_table(ev_rows)
                else:
                    st.caption("暂无状态机事件。")

                with st.expander("查看操作历史记录", expanded=False):
                    for idx, log_line in enumerate(reversed(session.action_logs), start=1):
                        st.write(f"{idx}. {log_line}")

    # ================================================================== Tab 2
    with tab_scenario:
        if session is None or selected_image_bgr is None:
            st.info("请先在左侧边栏加载一张货架图。")
        else:
            st.subheader("🎬 自定义多商品剧本推演（自选拿走与放回组合 → 帧级回放与 GIF 导出）")
            st.caption(
                "不同于原命令行固定拿取 2 个商品，这里可以自由勾选任意数量商品作为“拿走目标”，并任选其中若干件模拟“中途放回”，完整推演双视角视觉流水线。"
            )
            all_gids = list(session.shelf_items.keys())
            sc1, sc2 = st.columns(2)
            with sc1:
                take_gids = st.multiselect(
                    "1) 选择本轮要拿走的商品（可多选）",
                    options=all_gids,
                    default=all_gids[: min(2, len(all_gids))],
                    format_func=lambda g: f"#{g} {session.shelf_items[g].sku.display_name} (¥{session.shelf_items[g].sku.unit_price:.1f})",
                )
            with sc2:
                put_back_gids = st.multiselect(
                    "2) 从中任选要中途放回的商品（可选）",
                    options=take_gids,
                    default=take_gids[1:2] if len(take_gids) >= 2 else [],
                    format_func=lambda g: f"#{g} {session.shelf_items[g].sku.display_name}",
                )

            if st.button("🚀 运行自定义双摄剧本推演", type="primary", disabled=not take_gids):
                with st.spinner("正在构造双视角序列并执行逐阶段视觉检测、ReID、匈牙利匹配与状态机推演..."):
                    matcher = CrossViewMatcher(
                        w_feat=config.matching.w_feat,
                        w_cls=config.matching.w_cls,
                        w_spatial=config.matching.w_spatial,
                        max_match_cost=max_match_cost,
                        occ_iou_thresh=config.matching.occ_iou_thresh,
                        occ_weight_factor=config.matching.occ_weight_factor,
                        row_bands=[tuple(b) for b in config.matching.row_bands],
                    )
                    snaps, sc_receipt = run_custom_scenario_simulation(
                        base_left_bgr=selected_image_bgr,
                        initial_items=session.shelf_items,
                        take_gids=take_gids,
                        put_back_gids=put_back_gids,
                        detector=detector,
                        extractor=extractor,
                        matcher=matcher,
                        catalog=catalog,
                        missing_frames_thresh=missing_frames,
                        reappear_frames_thresh=reappear_frames,
                        max_side=max_side,
                    )
                    st.session_state["scenario_snapshots"] = snaps
                    st.session_state["scenario_receipt"] = sc_receipt
                    st.session_state.pop("scenario_gif", None)

            snaps = st.session_state.get("scenario_snapshots")
            sc_receipt = st.session_state.get("scenario_receipt")
            if snaps:
                frame_pos = st.slider(
                    "拖动查看任意一帧的双视角识别与状态机迁移",
                    min_value=0,
                    max_value=len(snaps) - 1,
                    value=len(snaps) - 1,
                )
                cur_snap: FrameSnapshot = snaps[frame_pos]
                rgb = render_dual_view_canvas(
                    cur_snap,
                    catalog,
                    show_match_lines=show_match_lines,
                    show_unmatched=show_unmatched,
                    target_height=500,
                )
                st.image(rgb, caption=cur_snap.action_note, use_container_width=True)

                g_col1, g_col2 = st.columns([1.2, 1.0])
                with g_col1:
                    st.markdown("##### 当前帧各商品状态机状态")
                    state_rows = [
                        {
                            "Global ID": f"#{gid}",
                            "商品": session.shelf_items[gid].sku.display_name if gid in session.shelf_items else f"#{gid}",
                            "状态": f"{STATE_BADGE.get(stt, (stt.value, ''))[0]} ({stt.value})",
                        }
                        for gid, stt in sorted(cur_snap.item_states.items())
                    ]
                    render_markdown_table(state_rows)

                    if st.button("🎞️ 生成该自定义剧本的演示 GIF", use_container_width=True):
                        with st.spinner("正在编码 GIF 动图..."):
                            st.session_state["scenario_gif"] = export_snapshots_gif(
                                snaps, catalog, show_match_lines=show_match_lines, fps=5.0
                            )
                    if st.session_state.get("scenario_gif"):
                        st.download_button(
                            "⬇️ 下载自定义演示 GIF",
                            data=st.session_state["scenario_gif"],
                            file_name="custom_dualcam_demo.gif",
                            mime="image/gif",
                            use_container_width=True,
                        )
                with g_col2:
                    if sc_receipt is not None:
                        render_receipt_panel(sc_receipt)

    # ================================================================== Tab 3
    with tab_video:
        st.subheader("📹 双视角视频流端到端检测与结算")
        st.caption("上传左路视频与右路视频（若仅上传左路视频，系统将自动构造镜像+光照扰动的右路模拟双摄）。")
        vc1, vc2 = st.columns(2)
        left_vid = vc1.file_uploader("左视角视频（MP4 / AVI / MOV）", type=["mp4", "avi", "mov"], key="vid_left")
        right_vid = vc2.file_uploader("右视角视频（可选，留空自动构造）", type=["mp4", "avi", "mov"], key="vid_right")
        max_vid_frames = st.slider("最多处理抽样帧数（避免长视频等待过久）", 10, 120, 36, 2)
        vid_stride = st.slider("抽帧步长（每隔 N 帧推理 1 帧）", 1, 10, 2, 1)

        if st.button("▶️ 开始运行视频流双摄检测", type="primary", disabled=(left_vid is None)):
            with tempfile.TemporaryDirectory() as tmpdir:
                left_path = Path(tmpdir) / "left.mp4"
                left_path.write_bytes(left_vid.getvalue())
                cap_l = cv2.VideoCapture(str(left_path))
                cap_r = None
                if right_vid is not None:
                    right_path = Path(tmpdir) / "right.mp4"
                    right_path.write_bytes(right_vid.getvalue())
                    cap_r = cv2.VideoCapture(str(right_path))

                matcher = CrossViewMatcher(
                    w_feat=config.matching.w_feat,
                    w_cls=config.matching.w_cls,
                    w_spatial=config.matching.w_spatial,
                    max_match_cost=max_match_cost,
                    occ_iou_thresh=config.matching.occ_iou_thresh,
                    occ_weight_factor=config.matching.occ_weight_factor,
                    row_bands=[tuple(b) for b in config.matching.row_bands],
                )
                tracker = GlobalTracker()
                fsm = TransactionFSM(
                    missing_frames_thresh=missing_frames,
                    reappear_frames_thresh=reappear_frames,
                )
                rng = random.Random(42)
                vid_snaps: list[FrameSnapshot] = []
                door_opened = False
                raw_idx = 0
                proc_idx = 0
                progress = st.progress(0.0, text="正在逐帧处理视频...")

                while proc_idx < max_vid_frames:
                    ok_l, frame_l = cap_l.read()
                    if not ok_l:
                        break
                    if cap_r is not None:
                        ok_r, frame_r = cap_r.read()
                        if not ok_r:
                            break
                    else:
                        frame_r = _make_right_view(frame_l, rng)

                    raw_idx += 1
                    if (raw_idx - 1) % vid_stride != 0:
                        continue

                    frame_l = _resize_max_side(frame_l, max_side)
                    frame_r = _resize_max_side(frame_r, max_side)

                    det_a = detector.detect(frame_l)
                    det_b = detector.detect(frame_r)
                    feats_a = extractor.extract_from_detection(frame_l, det_a)
                    feats_b = extractor.extract_from_detection(frame_r, det_b)
                    items_a = [
                        DetectionItem(tuple(float(v) for v in box), int(cid), float(conf), feat)
                        for box, cid, conf, feat in zip(det_a.boxes, det_a.class_ids, det_a.scores, feats_a)
                    ]
                    items_b = [
                        DetectionItem(tuple(float(v) for v in box), int(cid), float(conf), feat)
                        for box, cid, conf, feat in zip(det_b.boxes, det_b.class_ids, det_b.scores, feats_b)
                    ]
                    match = matcher.match(
                        items_a,
                        items_b,
                        img_size_a=(frame_l.shape[1], frame_l.shape[0]),
                        img_size_b=(frame_r.shape[1], frame_r.shape[0]),
                        assign_global_ids=False,
                    )
                    objects = _build_objects(match, items_a, items_b)
                    gids = tracker.update([o.feat for o in objects], [o.cls_id for o in objects], proc_idx)
                    visible = [(gid, o.cls_id) for gid, o in zip(gids, objects)]
                    if not door_opened and visible:
                        fsm.open_door(visible)
                        door_opened = True
                    elif door_opened:
                        fsm.step(visible)

                    vid_snaps.append(
                        FrameSnapshot(
                            frame_idx=proc_idx,
                            left_bgr=frame_l,
                            right_bgr=frame_r,
                            items_a=items_a,
                            items_b=items_b,
                            match=match,
                            objects=objects,
                            gids=gids,
                            door_state=fsm.door_state,
                            item_states={gid: rec.state for gid, rec in fsm.records.items()},
                            action_note=f"视频抽样帧 #{proc_idx + 1}",
                        )
                    )
                    proc_idx += 1
                    progress.progress(min(1.0, proc_idx / max_vid_frames), text=f"已处理 {proc_idx}/{max_vid_frames} 帧...")

                cap_l.release()
                if cap_r is not None:
                    cap_r.release()
                progress.empty()

                vid_summary = fsm.close_door() if door_opened else None
                st.session_state["video_snapshots"] = vid_snaps
                st.session_state["video_receipt"] = catalog.build_receipt(vid_summary) if vid_summary else None

        v_snaps = st.session_state.get("video_snapshots")
        v_receipt = st.session_state.get("video_receipt")
        if v_snaps:
            v_pos = st.slider("拖动查看视频推理帧", 0, len(v_snaps) - 1, len(v_snaps) - 1, key="vid_slider")
            v_rgb = render_dual_view_canvas(
                v_snaps[v_pos],
                catalog,
                show_match_lines=show_match_lines,
                show_unmatched=show_unmatched,
                target_height=480,
            )
            st.image(v_rgb, caption=v_snaps[v_pos].action_note, use_container_width=True)
            if v_receipt is not None:
                render_receipt_panel(v_receipt)

    # ================================================================== Tab 4
    with tab_arch:
        st.subheader("📊 系统技术架构与实验结果总览")
        charts = [
            ("系统架构图", POSTER_CHARTS_DIR / "fig0_system_architecture.png"),
            ("双视角消融实验对比", POSTER_CHARTS_DIR / "fig3_ablation_comparison.png"),
            ("模型训练收敛曲线", POSTER_CHARTS_DIR / "fig1_training_curves.png"),
            ("RPC 数据集分布", POSTER_CHARTS_DIR / "fig2_dataset_dist.png"),
        ]
        existing_charts = [(title, p) for title, p in charts if p.exists()]
        if existing_charts:
            for i in range(0, len(existing_charts), 2):
                cols = st.columns(2)
                for col, (title, p) in zip(cols, existing_charts[i : i + 2]):
                    with col:
                        st.markdown(f"##### {title}")
                        st.image(str(p), use_container_width=True)
        else:
            st.info("未在 `assets/poster_charts/` 下找到图表文件。")


if __name__ == "__main__":
    main()
