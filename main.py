"""双路（双摄）端到端联调入口：检测 -> ReID -> 跨视角匹配 -> 交易状态机 -> 可视化。

核心流程（每帧）
----------------
1. 左右两路各跑一次 YOLOv8 检测；
2. 对每个检测框裁剪并提取 512 维 ReID 特征；
3. ``CrossViewMatcher`` 用外观余弦距离 + 类别约束 + 层板空间先验 + 遮挡降权做匈牙利匹配；
4. 用轻量 ``GlobalTracker`` 把每帧融合后的目标关联到稳定的 Global ID（FSM 依赖跨帧 ID）；
5. ``TransactionFSM`` 根据“目标是否持续可见”判定拿取/放回，关门时输出结算；
6. 渲染双视角画面、检测框、Global ID、柜门状态与结算结果。

输入模式
--------
* 不指定 ``--left/--right``：自动用 RPC val2019 真实货架图模拟双视角序列
  （右视角为镜像 + 亮度偏移），并按既定帧号“拿走 / 放回”两个商品，方便观察状态机；
* ``--left 0 --right 1``：两个摄像头；
* ``--left left.mp4 --right right.mp4``：两段视频；
* ``--left dir_a --right dir_b``：两个图片序列目录。

输出默认写入 ``assets/demo_dual_cam.mp4`` 与 ``assets/demo_dual_cam.gif``。

用法
----
    python main.py                         # 合成双视角演示（默认）
    python main.py --frames 90 --max-side 1080
    python main.py --left 0 --right 1 --limit 300
    python main.py --left a.mp4 --right b.mp4 --no-gif
"""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import AppConfig, describe_device, load_app_config, resolve_path  # noqa: E402
from core.cross_view_matcher import CrossViewMatcher, CrossViewMatchOutput, DetectionItem  # noqa: E402
from core.transaction_fsm import DoorState, TransactionFSM, TransactionSummary  # noqa: E402
from models.detector import Detection, YOLODetector  # noqa: E402
from models.reid_extractor import ReIDExtractor  # noqa: E402

ASSETS_DIR = PROJECT_ROOT / "assets"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------------------
# 跨帧 Global ID 关联
# ---------------------------------------------------------------------------
@dataclass
class _Track:
    """一条跨帧目标轨迹。"""

    gid: int
    label: int
    feat: np.ndarray
    last_frame: int


class GlobalTracker:
    """用 ReID 特征把相邻帧的检测结果串成稳定 Global ID。

    ``CrossViewMatcher`` 每帧分配的是临时编号，交易状态机需要跨帧一致的 ID，
    因此这里做一次“特征 + 类别”的一对一匹配；匹配失败则新建 ID。
    """

    def __init__(self, sim_thresh: float = 0.55, max_age: int = 80, ema: float = 0.7) -> None:
        self.sim_thresh = float(sim_thresh)
        self.max_age = int(max_age)
        self.ema = float(ema)
        self.tracks: list[_Track] = []
        self._next_id = 1

    def update(self, features: Sequence[np.ndarray], labels: Sequence[int], frame_idx: int) -> list[int]:
        """返回与输入目标一一对应的 Global ID 列表。"""
        features_arr = np.asarray(features, dtype=np.float32)
        labels_arr = np.asarray(labels, dtype=np.int64)
        if features_arr.size == 0:
            return []

        active = [track for track in self.tracks if frame_idx - track.last_frame <= self.max_age]
        assigned: list[int | None] = [None] * len(features_arr)

        if active:
            track_feats = np.stack([track.feat for track in active], axis=0)
            similarity = np.clip(features_arr @ track_feats.T, -1.0, 1.0)
            cost = 1.0 - similarity
            for col, track in enumerate(active):
                cost[labels_arr != track.label, col] = 1e6  # 类别不同不允许关联
            rows, cols = linear_sum_assignment(cost)
            for row, col in zip(rows, cols):
                if similarity[row, col] < self.sim_thresh:
                    continue
                track = active[col]
                fused = self.ema * track.feat + (1.0 - self.ema) * features_arr[row]
                norm = float(np.linalg.norm(fused))
                track.feat = fused / norm if norm > 1e-8 else features_arr[row]
                track.last_frame = frame_idx
                assigned[row] = track.gid

        for index, gid in enumerate(assigned):
            if gid is not None:
                continue
            feat = features_arr[index]
            norm = float(np.linalg.norm(feat))
            feat = feat / norm if norm > 1e-8 else feat
            track = _Track(gid=self._next_id, label=int(labels_arr[index]), feat=feat, last_frame=frame_idx)
            self._next_id += 1
            self.tracks.append(track)
            assigned[index] = track.gid

        return [int(gid) for gid in assigned]


# ---------------------------------------------------------------------------
# 单帧融合目标
# ---------------------------------------------------------------------------
@dataclass
class FusedObject:
    """跨视角匹配后的一个物理商品目标（可能只在一路可见）。"""

    cls_id: int
    conf: float
    feat: np.ndarray
    idx_a: int | None
    idx_b: int | None
    box_a: tuple[float, float, float, float] | None
    box_b: tuple[float, float, float, float] | None


def _build_objects(
    match: CrossViewMatchOutput,
    items_a: Sequence[DetectionItem],
    items_b: Sequence[DetectionItem],
) -> list[FusedObject]:
    """把匹配结果整理成统一目标列表（匹配对 + 单路未匹配）。"""
    objects: list[FusedObject] = []
    for pair in match.matched_pairs:
        item_a = items_a[pair.cam_a_idx]
        item_b = items_b[pair.cam_b_idx]
        objects.append(
            FusedObject(
                cls_id=int(pair.fused_cls_id),
                conf=float(pair.fused_conf),
                feat=np.asarray(pair.fused_feat, dtype=np.float32),
                idx_a=pair.cam_a_idx,
                idx_b=pair.cam_b_idx,
                box_a=tuple(item_a.bbox),
                box_b=tuple(item_b.bbox),
            )
        )
    for index in match.unmatched_a:
        item = items_a[index]
        objects.append(
            FusedObject(
                cls_id=int(item.cls_id),
                conf=float(item.conf),
                feat=np.asarray(item.feat, dtype=np.float32),
                idx_a=index,
                idx_b=None,
                box_a=tuple(item.bbox),
                box_b=None,
            )
        )
    for index in match.unmatched_b:
        item = items_b[index]
        objects.append(
            FusedObject(
                cls_id=int(item.cls_id),
                conf=float(item.conf),
                feat=np.asarray(item.feat, dtype=np.float32),
                idx_a=None,
                idx_b=index,
                box_a=None,
                box_b=tuple(item.bbox),
            )
        )
    return objects


# ---------------------------------------------------------------------------
# 合成双视角序列（RPC val2019 真实图 + 商品擦除）
# ---------------------------------------------------------------------------
def _resize_max_side(image: np.ndarray, max_side: int) -> np.ndarray:
    if max_side <= 0:
        return image
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    if scale >= 1.0:
        return image
    return cv2.resize(image, (int(round(width * scale)), int(round(height * scale))), interpolation=cv2.INTER_AREA)


def _box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    x1, y1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    x2, y2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _erase_boxes(image: np.ndarray, boxes: Sequence[Sequence[float]], pad: int = 4) -> np.ndarray:
    """用 inpaint 抹掉指定商品（模拟被拿走），返回新图。"""
    height, width = image.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    for box in boxes:
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        mask[max(0, y1 - pad): min(height, y2 + pad), max(0, x1 - pad): min(width, x2 + pad)] = 255
    return cv2.inpaint(image, mask, 5, cv2.INPAINT_TELEA)


def _verified_candidates(
    image: np.ndarray, detection: Detection, detector: YOLODetector, max_check: int = 6
) -> list[int]:
    """挑出“擦除后检测会消失”的孤立商品索引，保证演示事件一定触发。"""
    height, width = image.shape[:2]
    boxes = detection.boxes
    if len(boxes) == 0:
        return []
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = np.argsort(-areas)
    candidates: list[int] = []
    for index in order[:max_check]:
        box = boxes[index]
        area_ratio = float(areas[index]) / float(height * width)
        if area_ratio < 0.012 or float(detection.scores[index]) < 0.5:
            continue
        if box[0] < 6 or box[1] < 6 or box[2] > width - 6 or box[3] > height - 6:
            continue
        max_iou = max(
            (_box_iou(box, other) for j, other in enumerate(boxes) if j != index), default=0.0
        )
        if max_iou > 0.03:  # 与其他商品重叠过多，擦除会破坏邻居
            continue
        erased = _erase_boxes(image, [box])
        after = detector.detect(erased)
        if any(_box_iou(box, other) > 0.3 for other in after.boxes):
            continue
        candidates.append(int(index))
    return candidates


@dataclass
class _DemoScene:
    """可播放的合成双视角帧序列。"""

    left_frames: list[np.ndarray]
    right_frames: list[np.ndarray]
    schedule: str
    products: list[tuple[int, str]]  # (cls_id, "purchase" | "put_back")


def _make_right_view(image: np.ndarray, rng: random.Random) -> np.ndarray:
    """模拟第二路相机：水平镜像 + 亮度/对比度偏移 + 轻微平移。"""
    flipped = cv2.flip(image, 1)
    height, width = flipped.shape[:2]
    dx, dy = rng.uniform(-0.01, 0.01) * width, rng.uniform(-0.01, 0.01) * height
    matrix = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    shifted = cv2.warpAffine(flipped, matrix, (width, height), borderMode=cv2.BORDER_REFLECT)
    gain = rng.uniform(0.92, 0.98)
    bias = rng.uniform(-6.0, 4.0)
    return np.clip(shifted.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)


def _select_demo_image(
    source_dir: Path,
    detector: YOLODetector,
    image_path: Path | None,
    max_side: int,
    scan_limit: int,
) -> tuple[Path, np.ndarray, Detection, list[int]]:
    """在 val2019 中挑选一张商品较多、且存在可安全擦除商品的正样本。"""
    if image_path is not None:
        paths = [resolve_path(image_path)]
    else:
        paths = sorted(p for p in source_dir.glob("*.jpg"))[: max(1, scan_limit)]

    fallback: tuple[Path, np.ndarray, Detection, list[int]] | None = None
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            continue
        image = _resize_max_side(image, max_side)
        detection = detector.detect(image)
        candidates = _verified_candidates(image, detection, detector)
        if len(candidates) >= 2 and len(detection) >= 6:
            return path, image, detection, candidates
        if candidates and fallback is None:
            fallback = (path, image, detection, candidates)

    if fallback is not None:
        return fallback
    raise RuntimeError(
        "未找到可用于演示的图像（需要至少一个擦除后检测消失的商品），"
        "请用 --image 指定 RPC val2019 中的图片。"
    )


def build_synthetic_scene(
    config: AppConfig,
    detector: YOLODetector,
    frames: int,
    max_side: int,
    seed: int,
    scan_limit: int,
    image_path: Path | None = None,
) -> _DemoScene:
    """构造“两件商品被拿走 / 其中一件放回”的合成双视角序列。"""
    source_dir = config.paths.rpc_root / "val2019"
    path, base, detection, candidate_indices = _select_demo_image(
        source_dir, detector, image_path, max_side, scan_limit
    )

    # 优先选择不同 SKU 的两个候选，便于结算面板展示
    first = candidate_indices[0]
    second = next(
        (i for i in candidate_indices[1:] if int(detection.class_ids[i]) != int(detection.class_ids[first])),
        candidate_indices[1] if len(candidate_indices) > 1 else None,
    )
    box_a = tuple(float(v) for v in detection.boxes[first])
    cls_a = int(detection.class_ids[first])
    box_b = tuple(float(v) for v in detection.boxes[second]) if second is not None else None
    cls_b = int(detection.class_ids[second]) if second is not None else None

    start_frame = max(6, frames // 8)
    hold_b = max(20, config.transaction.missing_frames_thresh + 8)
    restore_frame = start_frame + hold_b
    if box_b is not None and restore_frame + 12 >= frames:
        frames = restore_frame + 20

    rng = random.Random(seed)
    states_left = {
        "both": base,
        "no_a": _erase_boxes(base, [box_a]),
        "no_ab": _erase_boxes(base, [box_a, box_b]) if box_b is not None else None,
    }
    states_right = {key: _make_right_view(value, rng) for key, value in states_left.items() if value is not None}

    left_frames: list[np.ndarray] = []
    right_frames: list[np.ndarray] = []
    for index in range(frames):
        if index < start_frame:
            key = "both"
        elif box_b is not None and index < restore_frame:
            key = "no_ab"
        else:
            key = "no_a"
        left_frames.append(states_left[key])
        right_frames.append(states_right[key])

    products = [(cls_a, "purchase")]
    if box_b is not None:
        products.append((int(cls_b), "put_back"))
    schedule = (
        f"源图={path.name}，帧数={frames}，第 {start_frame} 帧拿走 A(cls={cls_a})"
        + (f" 与 B(cls={cls_b})，第 {restore_frame} 帧放回 B" if box_b is not None else "")
    )
    print(f"[demo] {schedule}")
    return _DemoScene(left_frames, right_frames, schedule, products)


# ---------------------------------------------------------------------------
# 视频 / 摄像头 / 图片目录输入
# ---------------------------------------------------------------------------
def _video_iterator(capture: cv2.VideoCapture) -> Iterator[np.ndarray]:
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame
    finally:
        capture.release()


def _image_dir_iterator(directory: Path) -> Iterator[np.ndarray]:
    for path in sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
        image = cv2.imread(str(path))
        if image is not None:
            yield image


def _camera_backend_candidates(requested: str = "auto") -> list[tuple[str, int]]:
    """按平台给出摄像头采集后端顺序。

    Windows 默认走 DirectShow（MSMF 次之），避免 OpenCV 默认 FFMPEG 后端
    在打开摄像头时提示 ``libavdevice`` 未编译的错误。
    """
    named = {
        "dshow": ("dshow", getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY)),
        "msmf": ("msmf", getattr(cv2, "CAP_MSMF", cv2.CAP_ANY)),
        "v4l2": ("v4l2", getattr(cv2, "CAP_V4L2", cv2.CAP_ANY)),
    }
    if requested in named:
        return [named[requested]]

    candidates: list[tuple[str, int]] = []
    if sys.platform.startswith("win"):
        candidates = [named["dshow"], named["msmf"]]
    elif sys.platform.startswith("linux"):
        candidates = [named["v4l2"]]
    candidates.append(("any", cv2.CAP_ANY))
    return candidates


def _camera_iterator(capture: cv2.VideoCapture, first_frame: np.ndarray) -> Iterator[np.ndarray]:
    """把“打开时验证用的首帧”一起交给流水线，避免丢帧。"""
    try:
        yield first_frame
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame
    finally:
        capture.release()


def _open_camera(index: int, backend: str) -> tuple[Iterator[np.ndarray], float]:
    """带后端回退地打开摄像头，并用真实读帧验证设备可用。"""
    tried: list[str] = []
    for name, flag in _camera_backend_candidates(backend):
        tried.append(name)
        capture = cv2.VideoCapture(index, flag)
        if capture.isOpened():
            ok, frame = capture.read()
            if ok and frame is not None:
                fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
                if fps <= 0 or fps > 240:
                    fps = 30.0
                print(f"[demo] 摄像头 {index} 已打开（后端={name}，{frame.shape[1]}x{frame.shape[0]}@{fps:.0f}fps）")
                return _camera_iterator(capture, frame), fps
        capture.release()

    raise RuntimeError(
        f"无法打开摄像头 {index}（已尝试后端：{', '.join(tried)}）。\n"
        "常见原因：设备序号不对（笔记本通常只有 0）、被其他程序占用、或没有第二台相机。\n"
        "排查：python main.py --list-cameras\n"
        "单摄像头联调：python main.py --left 0 --right 0（同一设备打开两次）\n"
        "无真实相机：python main.py（合成双视角），或 --left/--right 指向两段视频 / 两个图片目录。"
    )


def probe_cameras(backend: str = "auto", max_index: int = 5) -> list[int]:
    """探测可打开且能读到一帧的摄像头索引（打开失败/读帧失败均跳过）。"""
    found: list[int] = []
    for index in range(max(1, max_index)):
        for _, flag in _camera_backend_candidates(backend):
            capture = cv2.VideoCapture(index, flag)
            if capture.isOpened():
                ok, _ = capture.read()
                capture.release()
                if ok:
                    found.append(index)
                break
            capture.release()
    return found


def open_stream(spec: str, camera_backend: str = "auto") -> tuple[Iterator[np.ndarray], float]:
    """打开摄像头 / 视频 / 图片目录，返回 (帧迭代器, fps)。"""
    if spec.isdigit():
        return _open_camera(int(spec), camera_backend)

    path = Path(spec)
    if path.is_dir():
        return _image_dir_iterator(path), 10.0
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开视频 {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 15.0)
    return _video_iterator(capture), fps


# ---------------------------------------------------------------------------
# 渲染
# ---------------------------------------------------------------------------
def _gid_color(gid: int) -> tuple[int, int, int]:
    hue = int((gid * 47) % 180)
    hsv = np.uint8([[[hue, 210, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def _resize_to_height(image: np.ndarray, height: int) -> np.ndarray:
    scale = height / image.shape[0]
    return cv2.resize(image, (max(1, int(round(image.shape[1] * scale))), height), interpolation=cv2.INTER_AREA)


def _pad_width(image: np.ndarray, width: int) -> np.ndarray:
    pad = width - image.shape[1]
    if pad <= 0:
        return image
    return cv2.copyMakeBorder(image, 0, 0, 0, pad, cv2.BORDER_CONSTANT, value=(28, 28, 28))


def _overlay_lines(
    canvas: np.ndarray, lines: Sequence[str], origin: tuple[int, int], font_scale: float = 0.55
) -> None:
    if not lines:
        return
    thickness = 1
    sizes = [cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0] for line in lines]
    width = max(size[0] for size in sizes) + 18
    line_height = max(size[1] for size in sizes) + 10
    height = line_height * len(lines) + 12
    x, y = origin
    x = max(0, min(x, canvas.shape[1] - width))
    y = max(0, min(y, canvas.shape[0] - height))
    roi = canvas[y: y + height, x: x + width]
    overlay = np.full_like(roi, 18)
    cv2.addWeighted(overlay, 0.62, roi, 0.38, 0, roi)
    for row, line in enumerate(lines):
        cv2.putText(
            canvas,
            line,
            (x + 9, y + 9 + line_height * row + sizes[row][1]),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (240, 240, 240),
            thickness,
            cv2.LINE_AA,
        )


@dataclass
class FrameRenderData:
    """渲染一帧所需的全部信息（也用于关门后的结算画面）。"""

    left: np.ndarray
    right: np.ndarray
    items_a: list[DetectionItem]
    items_b: list[DetectionItem]
    objects: list[FusedObject]
    gids: list[int]
    frame_idx: int
    total: int | None


def render_frame(
    data: FrameRenderData,
    fsm: TransactionFSM,
    detector: YOLODetector,
    target_height: int = 720,
    settlement: TransactionSummary | None = None,
) -> np.ndarray:
    """拼接左右视角并绘制检测框、Global ID、匹配连线、柜门状态与结算。"""
    left_panel = _resize_to_height(data.left, target_height)
    right_panel = _resize_to_height(data.right, target_height)
    panel_width = max(left_panel.shape[1], right_panel.shape[1])
    left_panel = _pad_width(left_panel, panel_width)
    right_panel = _pad_width(right_panel, panel_width)
    gap = 10
    canvas = np.full((target_height, panel_width * 2 + gap, 3), 24, dtype=np.uint8)
    canvas[:, :panel_width] = left_panel
    canvas[:, panel_width + gap:] = right_panel

    scale_a = target_height / data.left.shape[0]
    scale_b = target_height / data.right.shape[0]
    offset_a, offset_b = 0, panel_width + gap

    def transform(box: Sequence[float], offset: int, scale: float) -> tuple[int, int, int, int]:
        x1 = int(round(float(box[0]) * scale)) + offset
        y1 = int(round(float(box[1]) * scale))
        x2 = int(round(float(box[2]) * scale)) + offset
        y2 = int(round(float(box[3]) * scale))
        return x1, y1, x2, y2

    # 先画跨视角连线（细线，避免遮挡检测框）
    gid_a = {obj.idx_a: gid for obj, gid in zip(data.objects, data.gids) if obj.idx_a is not None}
    gid_b = {obj.idx_b: gid for obj, gid in zip(data.objects, data.gids) if obj.idx_b is not None}
    for obj, gid in zip(data.objects, data.gids):
        if obj.box_a is None or obj.box_b is None:
            continue
        ax1, ay1, ax2, ay2 = transform(obj.box_a, offset_a, scale_a)
        bx1, by1, bx2, by2 = transform(obj.box_b, offset_b, scale_b)
        cv2.line(
            canvas,
            ((ax1 + ax2) // 2, (ay1 + ay2) // 2),
            ((bx1 + bx2) // 2, (by1 + by2) // 2),
            _gid_color(gid),
            1,
            cv2.LINE_AA,
        )

    def draw_boxes(items: Sequence[DetectionItem], gid_map: dict[int, int], offset: int, scale: float) -> None:
        for index, item in enumerate(items):
            gid = gid_map.get(index)
            if gid is None:
                continue
            x1, y1, x2, y2 = transform(item.bbox, offset, scale)
            color = _gid_color(gid)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            label = f"#{gid} {detector.class_name(item.cls_id)} {item.conf:.2f}"
            if len(label) > 26:
                label = label[:26]
            cv2.putText(
                canvas,
                label,
                (x1 + 2, max(14, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                color,
                1,
                cv2.LINE_AA,
            )

    draw_boxes(data.items_a, gid_a, offset_a, scale_a)
    draw_boxes(data.items_b, gid_b, offset_b, scale_b)

    matched = sum(1 for obj in data.objects if obj.idx_a is not None and obj.idx_b is not None)
    header = [
        f"Frame {data.frame_idx + 1}/{data.total or '?'}   Objects: {len(data.objects)}   Matched: {matched}",
        f"Initial inventory: {sum(fsm.initial_inventory.values())}   Visible now: {len(data.objects)}",
    ]
    _overlay_lines(canvas, header, (12, 12))

    door_open = fsm.door_state == DoorState.OPEN
    badge_color = (40, 170, 60) if door_open else (40, 40, 190)
    badge_text = "DOOR: OPEN" if door_open else "DOOR: CLOSED"
    cv2.rectangle(canvas, (canvas.shape[1] - 190, 12), (canvas.shape[1] - 12, 48), badge_color, -1)
    cv2.putText(
        canvas,
        badge_text,
        (canvas.shape[1] - 178, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(canvas, "LEFT CAM", (offset_a + 10, target_height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(canvas, "RIGHT CAM", (offset_b + 10, target_height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

    if settlement is not None:
        lines = ["SETTLEMENT", f"Purchased: {sum(item['count'] for item in settlement.purchased_items)}"]
        for item in settlement.purchased_items[:4]:
            lines.append(f"  - {item['count']} x {detector.class_name(int(item['cls_id']))}")
        lines.append(f"Put back: {settlement.put_back_count}")
        lines.append(f"Discrepancy: {'YES' if settlement.has_discrepancy else 'NO'}")
        line_height = 30
        width = 430
        height = line_height * len(lines) + 24
        x0 = (canvas.shape[1] - width) // 2
        y0 = (canvas.shape[0] - height) // 2
        roi = canvas[y0: y0 + height, x0: x0 + width]
        overlay = np.full_like(roi, 10)
        cv2.addWeighted(overlay, 0.72, roi, 0.28, 0, roi)
        cv2.rectangle(canvas, (x0, y0), (x0 + width, y0 + height), (90, 200, 90), 2)
        for row, line in enumerate(lines):
            cv2.putText(
                canvas,
                line,
                (x0 + 16, y0 + 32 + row * line_height),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62 if row == 0 else 0.55,
                (120, 240, 120) if row == 0 else (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
    return canvas


# ---------------------------------------------------------------------------
# 录制器（mp4 + gif）
# ---------------------------------------------------------------------------
class DemoRecorder:
    """边跑边写 mp4，并按间隔抽帧保存 GIF。"""

    def __init__(
        self,
        video_path: Path | None,
        gif_path: Path | None,
        fps: float,
        gif_stride: int = 3,
        gif_width: int = 960,
    ) -> None:
        self.video_path = video_path
        self.gif_path = gif_path
        self.fps = max(1.0, float(fps))
        self.gif_stride = max(1, int(gif_stride))
        self.gif_width = int(gif_width)
        self._writer: cv2.VideoWriter | None = None
        self._gif_frames: list[np.ndarray] = []
        self.frames_written = 0
        if video_path is not None:
            video_path.parent.mkdir(parents=True, exist_ok=True)
        if gif_path is not None:
            gif_path.parent.mkdir(parents=True, exist_ok=True)

    def _ensure_writer(self, frame: np.ndarray) -> None:
        if self._writer is not None or self.video_path is None:
            return
        height, width = frame.shape[:2]
        writer = cv2.VideoWriter(
            str(self.video_path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (width, height)
        )
        if not writer.isOpened():
            fallback = self.video_path.with_suffix(".avi")
            print(f"[demo] mp4 编码不可用，改写 {fallback.name}")
            writer = cv2.VideoWriter(str(fallback), cv2.VideoWriter_fourcc(*"XVID"), self.fps, (width, height))
            self.video_path = fallback
        if not writer.isOpened():
            print("[demo] 视频写入器初始化失败，跳过视频保存")
            self.video_path = None
            return
        self._writer = writer

    def add(self, frame: np.ndarray) -> None:
        if self.video_path is not None:
            self._ensure_writer(frame)
            if self._writer is not None:
                self._writer.write(frame)
        if self.gif_path is not None and self.frames_written % self.gif_stride == 0:
            scale = self.gif_width / frame.shape[1]
            small = cv2.resize(frame, (self.gif_width, int(round(frame.shape[0] * scale))))
            self._gif_frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        self.frames_written += 1

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            print(f"[demo] 视频已保存：{self.video_path}")
        if self.gif_path is not None and self._gif_frames:
            from PIL import Image

            images = [Image.fromarray(frame) for frame in self._gif_frames]
            duration = int(1000.0 * self.gif_stride / self.fps)
            images[0].save(
                self.gif_path,
                save_all=True,
                append_images=images[1:],
                duration=max(40, duration),
                loop=0,
                optimize=True,
            )
            print(f"[demo] 动图已保存：{self.gif_path}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run_pipeline(
    left_frames: Iterable[np.ndarray],
    right_frames: Iterable[np.ndarray],
    detector: YOLODetector,
    extractor: ReIDExtractor,
    matcher: CrossViewMatcher,
    fsm: TransactionFSM,
    recorder: DemoRecorder,
    limit: int = 0,
    total: int | None = None,
    target_height: int = 720,
    max_side: int = 0,
    show: bool = False,
) -> TransactionSummary:
    """逐帧串联检测、ReID、跨视角匹配、状态机与渲染。"""
    tracker = GlobalTracker()
    door_opened = False
    summary: TransactionSummary | None = None
    last_data: FrameRenderData | None = None
    processed = 0

    for left, right in zip(left_frames, right_frames):
        if limit and processed >= limit:
            break
        left = _resize_max_side(left, max_side)
        right = _resize_max_side(right, max_side)

        detection_a = detector.detect(left)
        detection_b = detector.detect(right)
        feats_a = extractor.extract_from_detection(left, detection_a)
        feats_b = extractor.extract_from_detection(right, detection_b)

        items_a = [
            DetectionItem(tuple(float(v) for v in box), int(cls_id), float(conf), feat)
            for box, cls_id, conf, feat in zip(detection_a.boxes, detection_a.class_ids, detection_a.scores, feats_a)
        ]
        items_b = [
            DetectionItem(tuple(float(v) for v in box), int(cls_id), float(conf), feat)
            for box, cls_id, conf, feat in zip(detection_b.boxes, detection_b.class_ids, detection_b.scores, feats_b)
        ]

        match = matcher.match(
            items_a,
            items_b,
            img_size_a=(left.shape[1], left.shape[0]),
            img_size_b=(right.shape[1], right.shape[0]),
            assign_global_ids=False,
        )
        objects = _build_objects(match, items_a, items_b)
        gids = tracker.update([obj.feat for obj in objects], [obj.cls_id for obj in objects], processed)

        visible = [(gid, obj.cls_id) for gid, obj in zip(gids, objects)]
        if not door_opened and visible:
            fsm.open_door(visible)
            door_opened = True
        elif door_opened:
            fsm.step(visible)

        data = FrameRenderData(left, right, items_a, items_b, objects, gids, processed, total)
        frame = render_frame(data, fsm, detector, target_height=target_height)
        recorder.add(frame)
        last_data = data
        processed += 1
        if show:
            try:
                cv2.imshow("DualCam Smart Retail", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
            except cv2.error:
                show = False

    if door_opened:
        summary = fsm.close_door()
        print(
            f"[demo] 结算：购买 {sum(item['count'] for item in summary.purchased_items)} 件，"
            f"放回 {summary.put_back_count} 件，库存差异={'是' if summary.has_discrepancy else '否'}"
        )
        for item in summary.purchased_items:
            print(f"       - {item['count']} x {detector.class_name(int(item['cls_id']))}")
    if show:
        cv2.destroyAllWindows()

    if summary is not None and last_data is not None:
        result_frame = render_frame(last_data, fsm, detector, target_height=target_height, settlement=summary)
        for _ in range(24):  # 结尾停留约 2 秒展示结算
            recorder.add(result_frame)
    return summary or TransactionSummary()


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DualCam-SmartRetail-Vision 双路联调与可视化演示")
    parser.add_argument("--config", default=None, help="配置文件路径")
    parser.add_argument("--left", default=None, help="左路：摄像头序号 / 视频 / 图片目录")
    parser.add_argument("--right", default=None, help="右路：摄像头序号 / 视频 / 图片目录")
    parser.add_argument(
        "--camera-backend",
        choices=("auto", "dshow", "msmf", "v4l2"),
        default="auto",
        help="摄像头采集后端（Windows 建议 dshow；auto 会按平台自动回退）",
    )
    parser.add_argument("--list-cameras", action="store_true", help="探测可用的摄像头序号后退出")
    parser.add_argument("--image", default=None, help="合成演示使用的 val2019 图片")
    parser.add_argument("--frames", type=int, default=72, help="合成演示总帧数")
    parser.add_argument("--scan", type=int, default=15, help="自动选图时最多扫描的 val2019 图片数")
    parser.add_argument("--max-side", type=int, default=960, help="输入图最长边（0 表示原始分辨率）")
    parser.add_argument("--device", default=None, help="推理设备，默认取配置")
    parser.add_argument("--conf", type=float, default=0.4, help="检测置信度阈值")
    parser.add_argument("--iou", type=float, default=None, help="NMS IoU 阈值")
    parser.add_argument("--fps", type=float, default=10.0, help="输出视频帧率")
    parser.add_argument("--limit", type=int, default=0, help="真实视频/摄像头最多处理帧数（0=不限）")
    parser.add_argument("--target-height", type=int, default=720, help="渲染画面高度")
    parser.add_argument("--out-video", default=str(ASSETS_DIR / "demo_dual_cam.mp4"))
    parser.add_argument("--out-gif", default=str(ASSETS_DIR / "demo_dual_cam.gif"))
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--show", action="store_true", help="实时弹窗预览（需要图形界面）")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    config = load_app_config(args.config)

    if args.list_cameras:
        cameras = probe_cameras(args.camera_backend, max_index=6)
        print(f"可用摄像头索引（{args.camera_backend}）：{cameras or '无'}")
        return 0

    device = args.device or config.detection.device
    print(f"[demo] 设备：{describe_device(device)}")

    detector = YOLODetector.from_config(
        config, device=args.device, conf_thres=args.conf, iou_thres=args.iou
    )
    extractor = ReIDExtractor.from_config(config, device=args.device)
    matcher = CrossViewMatcher.from_config(config)
    print(f"[demo] 检测权重：{config.paths.detector_weights}")
    print(f"[demo] ReID 权重：{config.paths.reid_ckpt}")

    if bool(args.left) != bool(args.right):
        raise SystemExit("--left 与 --right 必须同时提供，或同时省略以使用合成演示")

    if args.left and args.right:
        left_iter, left_fps = open_stream(args.left, args.camera_backend)
        right_iter, right_fps = open_stream(args.right, args.camera_backend)
        fps = min(left_fps, right_fps)
        total = args.limit or None
        print(f"[demo] 输入：left={args.left} right={args.right} fps={fps:.1f}")
    else:
        scene = build_synthetic_scene(
            config,
            detector,
            frames=args.frames,
            max_side=args.max_side,
            seed=args.seed,
            scan_limit=args.scan,
            image_path=Path(args.image) if args.image else None,
        )
        left_iter, right_iter = iter(scene.left_frames), iter(scene.right_frames)
        fps = args.fps
        total = len(scene.left_frames)
        print(f"[demo] 合成序列：{total} 帧，{scene.schedule}")

    recorder = DemoRecorder(
        video_path=None if args.no_video else resolve_path(args.out_video),
        gif_path=None if args.no_gif else resolve_path(args.out_gif),
        fps=fps,
    )
    pipeline_fsm = TransactionFSM.from_config(config)
    try:
        summary = run_pipeline(
            left_iter,
            right_iter,
            detector,
            extractor,
            matcher,
            pipeline_fsm,
            recorder,
            limit=args.limit,
            total=total,
            target_height=args.target_height,
            max_side=args.max_side,
            show=args.show,
        )
    finally:
        recorder.close()

    print(
        f"[demo] 完成：处理 {recorder.frames_written} 帧，"
        f"购买 {sum(item['count'] for item in summary.purchased_items)} 件，"
        f"放回 {summary.put_back_count} 件"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
