"""YOLOv8-nano inference wrapper with PyTorch and ONNX Runtime backends.

Public API
----------
``Detection``      : boxes (N, 4) xyxy, scores (N,), class_ids (N,).
``YOLODetector``   : ``detect(image)`` / ``detect_batch(images)``.

Input images are OpenCV-style BGR ``np.ndarray`` (H, W, 3), which is what the
dual-camera frame grabber produces. ``Detection`` keeps pixel coordinates in
the original image space.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from core.config import AppConfig, load_app_config, resolve_device, resolve_path


@dataclass
class Detection:
    """Detection result for a single image."""

    boxes: np.ndarray  # (N, 4) float32, xyxy in original pixel coordinates
    scores: np.ndarray  # (N,) float32
    class_ids: np.ndarray  # (N,) int64

    def __len__(self) -> int:
        return int(self.boxes.shape[0])

    @classmethod
    def empty(cls) -> "Detection":
        return cls(
            boxes=np.zeros((0, 4), dtype=np.float32),
            scores=np.zeros((0,), dtype=np.float32),
            class_ids=np.zeros((0,), dtype=np.int64),
        )

    def filter_by_score(self, threshold: float) -> "Detection":
        keep = self.scores >= threshold
        return Detection(self.boxes[keep], self.scores[keep], self.class_ids[keep])


def _as_bgr(image: np.ndarray) -> np.ndarray:
    """Normalize grayscale / BGRA input to a 3-channel BGR uint8 image."""
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        return np.repeat(image[:, :, None], 3, axis=2)
    if image.ndim == 3 and image.shape[2] == 4:
        return image[:, :, :3]
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    raise ValueError(f"Unsupported image shape: {image.shape}")


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> np.ndarray:
    """Greedy non-maximum suppression; returns kept indices."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(x2 - x1, 0.0) * np.maximum(y2 - y1, 0.0)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        inter_w = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
        inter_h = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]))
        inter = inter_w * inter_h
        union = areas[i] + areas[rest] - inter + 1e-9
        order = rest[(inter / union) <= iou_thres]
    return np.asarray(keep, dtype=np.int64)


def _letterbox(
    image: np.ndarray, new_size: tuple[int, int], color: tuple[int, int, int] = (114, 114, 114)
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping aspect ratio and pad to ``new_size`` = (height, width)."""
    import cv2

    h, w = image.shape[:2]
    ratio = min(new_size[0] / h, new_size[1] / w)
    new_w, new_h = int(round(w * ratio)), int(round(h * ratio))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = new_size[1] - new_w, new_size[0] - new_h
    left, top = int(round(pad_w / 2 - 0.1)), int(round(pad_h / 2 - 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, pad_h - top, left, pad_w - left, cv2.BORDER_CONSTANT, value=color
    )
    return padded, ratio, (left, top)


def _load_class_names(yolo_root: Path) -> list[str]:
    """从 prepare_data.py 导出的 class_map.json / classes.txt 读取类别名。"""
    class_map = yolo_root / "class_map.json"
    if class_map.exists():
        with class_map.open("r", encoding="utf-8") as fp:
            payload = json.load(fp)
        entries = sorted(payload.get("classes", []), key=lambda item: int(item["yolo_index"]))
        if entries:
            return [str(item["sku_name"]) for item in entries]
    classes_txt = yolo_root / "classes.txt"
    if classes_txt.exists():
        return [line.strip() for line in classes_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
    return []


class YOLODetector:
    """YOLOv8 detector supporting ``.pt`` (PyTorch) and ``.onnx`` weights."""

    def __init__(
        self,
        weights: str | Path,
        backend: str = "auto",
        device: str = "auto",
        img_size: int = 640,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        max_det: int = 100,
        class_agnostic_nms: bool = False,
        class_names: Sequence[str] | None = None,
    ) -> None:
        self.weights = str(weights)
        self.backend = backend.lower()
        if self.backend == "auto":
            self.backend = "onnx" if self.weights.lower().endswith(".onnx") else "torch"
        self.device = resolve_device(device)
        self.img_size = int(img_size)
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.max_det = int(max_det)
        self.class_agnostic_nms = bool(class_agnostic_nms)
        self.class_names: list[str] = list(class_names or [])

        self._model: Any = None
        self._session: Any = None
        self._input_name: str = ""
        if self.backend == "torch":
            self._init_torch()
        elif self.backend == "onnx":
            self._init_onnx()
        else:
            raise ValueError(f"Unsupported backend: {self.backend!r} (expected 'torch' or 'onnx')")

    # ------------------------------------------------------------------ init
    def _init_torch(self) -> None:
        from ultralytics import YOLO

        self._model = YOLO(self.weights)
        self._model.to(self.device)

    def _init_onnx(self) -> None:
        import onnxruntime as ort

        available = ort.get_available_providers()
        providers = ["CPUExecutionProvider"]
        if self.device.startswith("cuda") and "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self._session = ort.InferenceSession(self.weights, providers=providers)
        self._input_name = self._session.get_inputs()[0].name

    @classmethod
    def from_config(
        cls,
        config: AppConfig | None = None,
        weights: str | Path | None = None,
        backend: str | None = None,
        device: str | None = None,
        img_size: int | None = None,
        conf_thres: float | None = None,
        iou_thres: float | None = None,
    ) -> "YOLODetector":
        """从项目配置构造检测器；显式参数可覆盖配置值（用于演示调阈值）。"""
        app = config if config is not None else load_app_config()
        weights_path = resolve_path(weights) if weights is not None else app.paths.detector_weights
        if not Path(weights_path).exists():
            raise FileNotFoundError(
                f"检测权重不存在：{weights_path}\n"
                "请先运行 tools/train_yolo.py，或显式传入 weights=... 覆盖。"
            )
        return cls(
            weights=weights_path,
            backend=backend or app.detection.backend,
            device=device or app.detection.device,
            img_size=img_size or app.detection.img_size,
            conf_thres=app.detection.conf_thres if conf_thres is None else conf_thres,
            iou_thres=app.detection.iou_thres if iou_thres is None else iou_thres,
            max_det=app.detection.max_det,
            class_agnostic_nms=app.detection.class_agnostic_nms,
            class_names=_load_class_names(app.paths.yolo_root),
        )

    def class_name(self, class_id: int) -> str:
        """把类别索引转换为 SKU 名称（无类别表时退回 ``class_{id}``）。"""
        if 0 <= int(class_id) < len(self.class_names):
            return self.class_names[int(class_id)]
        return f"class_{int(class_id)}"

    # ------------------------------------------------------------ inference
    def detect(self, image: np.ndarray) -> Detection:
        """Run inference on one BGR image."""
        return self.detect_batch([image])[0]

    def detect_batch(self, images: Sequence[np.ndarray]) -> list[Detection]:
        """Run inference on a batch of BGR images."""
        if not images:
            return []
        if self.backend == "torch":
            return self._detect_torch(images)
        return [self._detect_onnx(img) for img in images]

    def _detect_torch(self, images: Sequence[np.ndarray]) -> list[Detection]:
        sources = [_as_bgr(img) for img in images]
        results = self._model.predict(
            source=sources,
            imgsz=self.img_size,
            conf=self.conf_thres,
            iou=self.iou_thres,
            max_det=self.max_det,
            device=self.device,
            verbose=False,
        )
        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                detections.append(Detection.empty())
                continue
            detections.append(
                Detection(
                    boxes=boxes.xyxy.cpu().numpy().astype(np.float32),
                    scores=boxes.conf.cpu().numpy().astype(np.float32),
                    class_ids=boxes.cls.cpu().numpy().astype(np.int64),
                )
            )
        return detections

    def _detect_onnx(self, image: np.ndarray) -> Detection:
        bgr = _as_bgr(image)
        padded, ratio, (pad_x, pad_y) = _letterbox(bgr, (self.img_size, self.img_size))
        blob = padded[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0

        preds = np.asarray(self._session.run(None, {self._input_name: blob})[0])
        if preds.ndim == 3:  # (1, 4 + nc, anchors)
            preds = preds[0]
        if preds.shape[0] < preds.shape[1]:  # (4 + nc, anchors) -> (anchors, 4 + nc)
            preds = preds.transpose(1, 0)

        boxes_xywh = preds[:, :4]
        scores_all = preds[:, 4:]
        class_ids = scores_all.argmax(axis=1).astype(np.int64)
        scores = scores_all[np.arange(len(class_ids)), class_ids].astype(np.float32)

        keep = scores >= self.conf_thres
        boxes_xywh, scores, class_ids = boxes_xywh[keep], scores[keep], class_ids[keep]
        if boxes_xywh.shape[0] == 0:
            return Detection.empty()

        cx, cy, bw, bh = boxes_xywh.T
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1).astype(np.float32)
        # Undo letterbox padding / scaling.
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / ratio
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / ratio

        nms_boxes = boxes if self.class_agnostic_nms else boxes + class_ids[:, None].astype(np.float32) * 4096.0
        idx = _nms(nms_boxes, scores, self.iou_thres)[: self.max_det]

        h, w = bgr.shape[:2]
        boxes = boxes[idx]
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)
        return Detection(boxes=boxes, scores=scores[idx], class_ids=class_ids[idx])
