"""交互式双视角智能零售会话引擎。

将 ``main.py`` 中的核心视觉管线（YOLOv8 检测 -> ResNet-18 ReID -> 跨视角匈牙利匹配
-> GlobalTracker -> TransactionFSM）封装为可由前端界面逐步驱动的交互式会话，支持：

1. **初始盘点**：加载货架图，自动识别所有商品并建立双视角 Global ID 与初始库存；
2. **自主选择商品拿取/放回**：用户任选商品执行“拿走”或“放回”，后台通过图像擦除与
   双视角变换构造新画面，真实走完检测、ReID、跨视角匹配与交易状态机更新；
3. **自定义剧本帧级推演**：自由选择多个拿走/放回商品，生成双视角帧序列并逐帧推演，
   支持网页拖动进度条回放与 GIF 导出；
4. **增强可视化渲染**：支持双视角匹配连线、SKU 聚焦高亮、状态徽章与结算面板。
"""

from __future__ import annotations

import io
import random
from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np
from PIL import Image

from core.config import AppConfig
from core.cross_view_matcher import CrossViewMatcher, CrossViewMatchOutput, DetectionItem
from core.sku_catalog import Receipt, SKUCatalog, SKUInfo
from core.transaction_fsm import DoorState, ItemTradeState, TransactionFSM, TransactionSummary
from main import (
    FusedObject,
    GlobalTracker,
    _build_objects,
    _erase_boxes,
    _gid_color,
    _make_right_view,
    _resize_max_side,
)
from models.detector import YOLODetector
from models.reid_extractor import ReIDExtractor


@dataclass
class ShelfItemInfo:
    """货架盘点出的单个物理商品（供界面展示与用户选择）。"""

    global_id: int
    cls_id: int
    sku: SKUInfo
    conf: float
    box_left: tuple[float, float, float, float] | None
    box_right: tuple[float, float, float, float] | None
    matched_both: bool
    crop_rgb: np.ndarray | None
    state: ItemTradeState = ItemTradeState.IN_SHELF


@dataclass
class FrameSnapshot:
    """单帧推理与渲染快照（用于帧级回放与实时看板）。"""

    frame_idx: int
    left_bgr: np.ndarray
    right_bgr: np.ndarray
    items_a: list[DetectionItem]
    items_b: list[DetectionItem]
    match: CrossViewMatchOutput
    objects: list[FusedObject]
    gids: list[int]
    door_state: DoorState
    item_states: dict[int, ItemTradeState]
    action_note: str = ""


def _crop_rgb(image_bgr: np.ndarray, box: tuple[float, float, float, float] | None, size: int = 128) -> np.ndarray | None:
    if box is None:
        return None
    h, w = image_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(round(box[0]))))
    y1 = max(0, min(h - 1, int(round(box[1]))))
    x2 = max(x1 + 1, min(w, int(round(box[2]))))
    y2 = max(y1 + 1, min(h, int(round(box[3]))))
    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    ch, cw = rgb.shape[:2]
    scale = size / max(ch, cw)
    new_w, new_h = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    return cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def render_dual_view_canvas(
    snapshot: FrameSnapshot,
    catalog: SKUCatalog,
    *,
    show_match_lines: bool = True,
    highlight_cls_ids: set[int] | None = None,
    highlight_gids: set[int] | None = None,
    show_unmatched: bool = True,
    target_height: int = 560,
) -> np.ndarray:
    """渲染增强版双视角可视化画布（返回 RGB 图像，便于 Streamlit 直接展示）。"""
    left_bgr = snapshot.left_bgr
    right_bgr = snapshot.right_bgr

    def resize_h(img: np.ndarray) -> tuple[np.ndarray, float]:
        scale = target_height / max(1, img.shape[0])
        new_w = max(1, int(round(img.shape[1] * scale)))
        return cv2.resize(img, (new_w, target_height), interpolation=cv2.INTER_AREA), scale

    left_r, scale_a = resize_h(left_bgr)
    right_r, scale_b = resize_h(right_bgr)
    gap = 12
    canvas = np.full((target_height, left_r.shape[1] + right_r.shape[1] + gap, 3), 24, dtype=np.uint8)
    offset_a = 0
    offset_b = left_r.shape[1] + gap
    canvas[:, offset_a : offset_a + left_r.shape[1]] = left_r
    canvas[:, offset_b : offset_b + right_r.shape[1]] = right_r

    def tx(box: tuple[float, float, float, float], offset: int, scale: float) -> tuple[int, int, int, int]:
        return (
            int(round(box[0] * scale)) + offset,
            int(round(box[1] * scale)),
            int(round(box[2] * scale)) + offset,
            int(round(box[3] * scale)),
        )

    def is_highlighted(gid: int, cls_id: int) -> bool:
        if not highlight_cls_ids and not highlight_gids:
            return True
        if highlight_gids and gid in highlight_gids:
            return True
        if highlight_cls_ids and cls_id in highlight_cls_ids:
            return True
        return False

    # 1. 可选：先画跨视角匹配连线（虚线感半透明叠加）
    if show_match_lines and snapshot.objects:
        overlay = canvas.copy()
        for gid, obj in zip(snapshot.gids, snapshot.objects):
            if obj.box_a is None or obj.box_b is None:
                continue
            if not is_highlighted(gid, obj.cls_id):
                continue
            ax1, ay1, ax2, ay2 = tx(obj.box_a, offset_a, scale_a)
            bx1, by1, bx2, by2 = tx(obj.box_b, offset_b, scale_b)
            pt_a = ((ax1 + ax2) // 2, (ay1 + ay2) // 2)
            pt_b = ((bx1 + bx2) // 2, (by1 + by2) // 2)
            color = _gid_color(gid)
            cv2.line(overlay, pt_a, pt_b, color, 1, cv2.LINE_AA)
            cv2.circle(overlay, pt_a, 4, color, -1, cv2.LINE_AA)
            cv2.circle(overlay, pt_b, 4, color, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0, canvas)

    # 2. 绘制左右两路检测框与 Global ID 标签
    for gid, obj in zip(snapshot.gids, snapshot.objects):
        matched_both = obj.box_a is not None and obj.box_b is not None
        if not matched_both and not show_unmatched:
            continue
        active_hl = is_highlighted(gid, obj.cls_id)
        color = _gid_color(gid) if active_hl else (105, 105, 105)
        thickness = 2 if active_hl else 1
        sku = catalog.get(obj.cls_id)
        tag = f"#{gid} {sku.sku_name[:16]} {obj.conf:.2f}"
        if not matched_both:
            tag = f"[1V] {tag}"

        for box, offset, scale in ((obj.box_a, offset_a, scale_a), (obj.box_b, offset_b, scale_b)):
            if box is None:
                continue
            x1, y1, x2, y2 = tx(box, offset, scale)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
            if active_hl:
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
                ty = max(th + 6, y1)
                cv2.rectangle(canvas, (x1, ty - th - 6), (min(canvas.shape[1] - 1, x1 + tw + 6), ty), color, -1)
                cv2.putText(
                    canvas,
                    tag,
                    (x1 + 3, ty - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    (15, 15, 15),
                    1,
                    cv2.LINE_AA,
                )

    # 3. 顶部与底部状态角标
    matched_cnt = sum(1 for o in snapshot.objects if o.box_a is not None and o.box_b is not None)
    door_open = snapshot.door_state == DoorState.OPEN
    badge_color = (46, 175, 78) if door_open else (60, 60, 200)
    badge_text = "DOOR: OPEN" if door_open else "DOOR: CLOSED"
    cv2.rectangle(canvas, (canvas.shape[1] - 176, 10), (canvas.shape[1] - 10, 42), badge_color, -1)
    cv2.putText(
        canvas,
        badge_text,
        (canvas.shape[1] - 164, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    info_text = f"Frame {snapshot.frame_idx} | Objects: {len(snapshot.objects)} | Matched Pairs: {matched_cnt}"
    (iw, ih), _ = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.rectangle(canvas, (10, 10), (22 + iw, 22 + ih + 8), (18, 18, 18), -1)
    cv2.putText(canvas, info_text, (16, 16 + ih), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1, cv2.LINE_AA)

    cv2.putText(
        canvas,
        "LEFT CAM (Primary)",
        (offset_a + 12, target_height - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "RIGHT CAM (Cross-View)",
        (offset_b + 12, target_height - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def export_snapshots_gif(
    snapshots: Sequence[FrameSnapshot],
    catalog: SKUCatalog,
    *,
    show_match_lines: bool = True,
    fps: float = 6.0,
    width: int = 960,
) -> bytes:
    """将一组帧快照导出为内存中的 GIF 字节流，便于浏览器一键下载。"""
    pil_frames: list[Image.Image] = []
    for snap in snapshots:
        rgb = render_dual_view_canvas(snap, catalog, show_match_lines=show_match_lines, target_height=480)
        h, w = rgb.shape[:2]
        scale = width / max(1, w)
        resized = cv2.resize(rgb, (width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        pil_frames.append(Image.fromarray(resized))

    buf = io.BytesIO()
    if pil_frames:
        duration = max(60, int(round(1000.0 / max(1.0, fps))))
        pil_frames[0].save(
            buf,
            format="GIF",
            save_all=True,
            append_images=pil_frames[1:],
            duration=duration,
            loop=0,
            optimize=True,
        )
    return buf.getvalue()


class InteractiveRetailSession:
    """可交互的双视角智能零售柜会话。"""

    def __init__(
        self,
        base_left_bgr: np.ndarray,
        detector: YOLODetector,
        extractor: ReIDExtractor,
        matcher: CrossViewMatcher,
        fsm: TransactionFSM,
        catalog: SKUCatalog,
        *,
        max_side: int = 960,
        seed: int = 42,
    ) -> None:
        self.base_left_bgr = _resize_max_side(base_left_bgr.copy(), max_side)
        self.detector = detector
        self.extractor = extractor
        self.matcher = matcher
        self.fsm = fsm
        self.catalog = catalog
        self.seed = int(seed)

        self.tracker = GlobalTracker()
        self.removed_gids: set[int] = set()
        self.shelf_items: dict[int, ShelfItemInfo] = {}
        self.history: list[FrameSnapshot] = []
        self.action_logs: list[str] = []
        self.summary: TransactionSummary | None = None
        self.receipt: Receipt | None = None
        self._frame_counter = 0

        self._initialize_shelf()

    def _run_dual_inference(
        self, left_bgr: np.ndarray, right_bgr: np.ndarray, frame_idx: int
    ) -> tuple[list[DetectionItem], list[DetectionItem], CrossViewMatchOutput, list[FusedObject], list[int]]:
        det_a = self.detector.detect(left_bgr)
        det_b = self.detector.detect(right_bgr)
        feats_a = self.extractor.extract_from_detection(left_bgr, det_a)
        feats_b = self.extractor.extract_from_detection(right_bgr, det_b)

        items_a = [
            DetectionItem(tuple(float(v) for v in box), int(cid), float(conf), feat)
            for box, cid, conf, feat in zip(det_a.boxes, det_a.class_ids, det_a.scores, feats_a)
        ]
        items_b = [
            DetectionItem(tuple(float(v) for v in box), int(cid), float(conf), feat)
            for box, cid, conf, feat in zip(det_b.boxes, det_b.class_ids, det_b.scores, feats_b)
        ]
        match = self.matcher.match(
            items_a,
            items_b,
            img_size_a=(left_bgr.shape[1], left_bgr.shape[0]),
            img_size_b=(right_bgr.shape[1], right_bgr.shape[0]),
            assign_global_ids=False,
        )
        objects = _build_objects(match, items_a, items_b)
        gids = self.tracker.update([obj.feat for obj in objects], [obj.cls_id for obj in objects], frame_idx)
        return items_a, items_b, match, objects, gids

    def _compose_views(self, step_seed: int) -> tuple[np.ndarray, np.ndarray]:
        boxes_to_erase = [
            self.shelf_items[gid].box_left
            for gid in sorted(self.removed_gids)
            if gid in self.shelf_items and self.shelf_items[gid].box_left is not None
        ]
        if boxes_to_erase:
            left_bgr = _erase_boxes(self.base_left_bgr, boxes_to_erase, pad=4)
        else:
            left_bgr = self.base_left_bgr.copy()
        right_bgr = _make_right_view(left_bgr, random.Random(step_seed))
        return left_bgr, right_bgr

    def _sync_item_states(self) -> dict[int, ItemTradeState]:
        states: dict[int, ItemTradeState] = {}
        for gid, item in self.shelf_items.items():
            rec = self.fsm.records.get(gid)
            if rec is not None:
                item.state = rec.state
            states[gid] = item.state
        return states

    def _initialize_shelf(self) -> None:
        left_bgr, right_bgr = self._compose_views(self.seed)
        items_a, items_b, match, objects, gids = self._run_dual_inference(left_bgr, right_bgr, 0)
        visible = [(gid, obj.cls_id) for gid, obj in zip(gids, objects)]
        self.fsm.open_door(visible)

        self.shelf_items.clear()
        for gid, obj in zip(gids, objects):
            sku = self.catalog.get(obj.cls_id)
            crop = _crop_rgb(left_bgr, obj.box_left if hasattr(obj, "box_left") else obj.box_a)
            self.shelf_items[gid] = ShelfItemInfo(
                global_id=gid,
                cls_id=obj.cls_id,
                sku=sku,
                conf=obj.conf,
                box_left=obj.box_a,
                box_right=obj.box_b,
                matched_both=(obj.box_a is not None and obj.box_b is not None),
                crop_rgb=crop,
                state=ItemTradeState.IN_SHELF,
            )

        states = self._sync_item_states()
        snap = FrameSnapshot(
            frame_idx=0,
            left_bgr=left_bgr,
            right_bgr=right_bgr,
            items_a=items_a,
            items_b=items_b,
            match=match,
            objects=objects,
            gids=gids,
            door_state=self.fsm.door_state,
            item_states=states,
            action_note=f"开门盘点完成：识别 {len(self.shelf_items)} 件商品",
        )
        self.history.append(snap)
        self.action_logs.append(snap.action_note)

    @property
    def latest_snapshot(self) -> FrameSnapshot:
        return self.history[-1]

    def apply_item_action(self, target_gids: Sequence[int], action: str) -> FrameSnapshot:
        """执行用户选择的商品操作：``action`` 为 ``'take'``（拿走）或 ``'put_back'``（放回）。"""
        if self.fsm.door_state != DoorState.OPEN:
            raise RuntimeError("柜门已关闭并结算，请点击“重新开门”开启新会话。")

        valid_gids = [int(g) for g in target_gids if int(g) in self.shelf_items]
        if not valid_gids:
            return self.latest_snapshot

        if action == "take":
            for gid in valid_gids:
                self.removed_gids.add(gid)
            step_frames = max(self.fsm.missing_frames_thresh + 2, 14)
            verb = "拿走"
        elif action == "put_back":
            for gid in valid_gids:
                self.removed_gids.discard(gid)
            step_frames = max(self.fsm.reappear_frames_thresh + 2, 8)
            verb = "放回"
        else:
            raise ValueError(f"Unsupported action: {action!r}")

        self._frame_counter += 1
        left_bgr, right_bgr = self._compose_views(self.seed + self._frame_counter)
        # 在新货架画面上真实运行一次完整视觉管线（检测 -> ReID -> 跨视角匹配 -> GlobalTracker）
        items_a, items_b, match, objects, gids = self._run_dual_inference(
            left_bgr, right_bgr, self.fsm.frame_idx + 1
        )
        visible = [(gid, obj.cls_id) for gid, obj in zip(gids, objects)]

        # 推进状态机足够帧数，使防抖迟滞完成状态迁移
        for _ in range(step_frames):
            self.fsm.step(visible)
            # 同步更新 tracker 中可见轨迹的 last_frame，避免长时间操作后轨迹过期
            for gid in gids:
                for track in self.tracker.tracks:
                    if track.gid == gid:
                        track.last_frame = self.fsm.frame_idx

        names = ", ".join(f"#{g} {self.shelf_items[g].sku.display_name}" for g in valid_gids)
        note = f"用户{verb}：{names}（推进 {step_frames} 帧验证）"
        states = self._sync_item_states()
        snap = FrameSnapshot(
            frame_idx=self.fsm.frame_idx,
            left_bgr=left_bgr,
            right_bgr=right_bgr,
            items_a=items_a,
            items_b=items_b,
            match=match,
            objects=objects,
            gids=gids,
            door_state=self.fsm.door_state,
            item_states=states,
            action_note=note,
        )
        self.history.append(snap)
        self.action_logs.append(note)
        return snap

    def close_and_settle(self) -> Receipt:
        """关门结算，返回结构化电子小票。"""
        if self.fsm.door_state == DoorState.OPEN:
            self.summary = self.fsm.close_door()
            self.receipt = self.catalog.build_receipt(self.summary)
            prev = self.latest_snapshot
            states = self._sync_item_states()
            snap = FrameSnapshot(
                frame_idx=self.fsm.frame_idx,
                left_bgr=prev.left_bgr,
                right_bgr=prev.right_bgr,
                items_a=prev.items_a,
                items_b=prev.items_b,
                match=prev.match,
                objects=prev.objects,
                gids=prev.gids,
                door_state=DoorState.CLOSED,
                item_states=states,
                action_note=f"关门结算完成：购买 {self.receipt.total_count} 件，实付 ¥{self.receipt.total_amount:.2f}",
            )
            self.history.append(snap)
            self.action_logs.append(snap.action_note)
        assert self.receipt is not None
        return self.receipt

    def estimate_cart(self) -> tuple[list[tuple[ShelfItemInfo, int]], float]:
        """实时估算当前待结算购物车（处于 TAKEN_OUT 状态的商品）。"""
        taken_items = [
            item for item in self.shelf_items.values() if item.state == ItemTradeState.TAKEN_OUT
        ]
        total = round(sum(item.sku.unit_price for item in taken_items), 2)
        return [(item, 1) for item in taken_items], total


def run_custom_scenario_simulation(
    base_left_bgr: np.ndarray,
    initial_items: dict[int, ShelfItemInfo],
    take_gids: Sequence[int],
    put_back_gids: Sequence[int],
    detector: YOLODetector,
    extractor: ReIDExtractor,
    matcher: CrossViewMatcher,
    catalog: SKUCatalog,
    *,
    missing_frames_thresh: int = 8,
    reappear_frames_thresh: int = 4,
    max_side: int = 960,
    seed: int = 42,
) -> tuple[list[FrameSnapshot], Receipt]:
    """根据用户自选的“拿走列表”和“中途放回列表”，生成完整双视角帧序列并逐帧运行管线。"""
    base = _resize_max_side(base_left_bgr.copy(), max_side)
    take_set = [int(g) for g in take_gids if int(g) in initial_items]
    put_back_set = [int(g) for g in put_back_gids if int(g) in take_set]
    keep_removed = [g for g in take_set if g not in put_back_set]

    def boxes_for(gids: Sequence[int]) -> list[tuple[float, float, float, float]]:
        return [
            initial_items[g].box_left
            for g in gids
            if g in initial_items and initial_items[g].box_left is not None
        ]

    stage_init_frames = 4
    stage_take_frames = missing_frames_thresh + 4
    stage_put_back_frames = (reappear_frames_thresh + 4) if put_back_set else 0
    total_frames = stage_init_frames + stage_take_frames + stage_put_back_frames

    left_init = base
    left_taken = _erase_boxes(base, boxes_for(take_set), pad=4) if take_set else base
    left_after_put_back = _erase_boxes(base, boxes_for(keep_removed), pad=4) if keep_removed else base

    rng = random.Random(seed)
    right_init = _make_right_view(left_init, rng)
    right_taken = _make_right_view(left_taken, rng)
    right_after_put_back = _make_right_view(left_after_put_back, rng)

    tracker = GlobalTracker()
    fsm = TransactionFSM(
        missing_frames_thresh=missing_frames_thresh,
        reappear_frames_thresh=reappear_frames_thresh,
    )
    snapshots: list[FrameSnapshot] = []
    door_opened = False

    # 为加快交互推演速度，每个阶段真实推理一次视觉特征，再逐帧驱动状态机并记录关键变化帧
    stage_specs = [
        ("开门盘点：全货架商品在架", left_init, right_init, stage_init_frames),
        (f"拿取阶段：移除商品 {take_set}", left_taken, right_taken, stage_take_frames),
    ]
    if put_back_set:
        stage_specs.append(
            (f"放回阶段：放回商品 {put_back_set}", left_after_put_back, right_after_put_back, stage_put_back_frames)
        )

    frame_idx = 0
    for note, left_img, right_img, count in stage_specs:
        det_a = detector.detect(left_img)
        det_b = detector.detect(right_img)
        feats_a = extractor.extract_from_detection(left_img, det_a)
        feats_b = extractor.extract_from_detection(right_img, det_b)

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
            img_size_a=(left_img.shape[1], left_img.shape[0]),
            img_size_b=(right_img.shape[1], right_img.shape[0]),
            assign_global_ids=False,
        )
        objects = _build_objects(match, items_a, items_b)
        gids = tracker.update([obj.feat for obj in objects], [obj.cls_id for obj in objects], frame_idx)
        visible = [(gid, obj.cls_id) for gid, obj in zip(gids, objects)]

        for local_step in range(count):
            if not door_opened and visible:
                fsm.open_door(visible)
                door_opened = True
            elif door_opened:
                fsm.step(visible)

            states = {gid: rec.state for gid, rec in fsm.records.items()}
            snapshots.append(
                FrameSnapshot(
                    frame_idx=frame_idx,
                    left_bgr=left_img,
                    right_bgr=right_img,
                    items_a=items_a,
                    items_b=items_b,
                    match=match,
                    objects=objects,
                    gids=gids,
                    door_state=fsm.door_state,
                    item_states=states,
                    action_note=f"{note}（帧 {frame_idx + 1}/{total_frames}）",
                )
            )
            frame_idx += 1

    summary = fsm.close_door() if door_opened else TransactionSummary()
    receipt = catalog.build_receipt(summary)
    if snapshots:
        last = snapshots[-1]
        snapshots.append(
            FrameSnapshot(
                frame_idx=frame_idx,
                left_bgr=last.left_bgr,
                right_bgr=last.right_bgr,
                items_a=last.items_a,
                items_b=last.items_b,
                match=last.match,
                objects=last.objects,
                gids=last.gids,
                door_state=DoorState.CLOSED,
                item_states={gid: rec.state for gid, rec in fsm.records.items()},
                action_note=f"关门结算：购买 {receipt.total_count} 件，实付 ¥{receipt.total_amount:.2f}",
            )
        )
    return snapshots, receipt
