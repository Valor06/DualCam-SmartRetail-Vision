"""ResNet-18 ReID feature extractor (512-d, L2-normalized).

Training script: ``tools/train_reid.py``. Checkpoints produced there contain
``{"state_dict": ..., "meta": {...}}`` so inference can rebuild the network
without extra arguments.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet18

from core.config import AppConfig, load_app_config, resolve_device, resolve_path

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ResNet18Embedder(nn.Module):
    """ResNet-18 backbone + BNNeck + linear classifier (classification training)."""

    def __init__(
        self,
        num_classes: int,
        embedding_dim: int = 512,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        weights = "IMAGENET1K_V1" if pretrained else None
        backbone = resnet18(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.bnneck = nn.BatchNorm1d(in_features)
        self.proj = nn.Identity() if embedding_dim == in_features else nn.Linear(in_features, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return un-normalized embedding in ``embedding_dim`` dimensions."""
        return self.proj(self.bnneck(self.backbone(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return classification logits."""
        return self.classifier(self.forward_features(x))


class ReIDExtractor:
    """Batched feature extractor; outputs L2-normalized ``(N, dim)`` float32."""

    def __init__(
        self,
        ckpt_path: str | Path,
        device: str = "auto",
        img_size: int | None = None,
        batch_size: int = 64,
        embedding_dim: int | None = None,
        num_classes: int | None = None,
    ) -> None:
        self.device = resolve_device(device)
        self.batch_size = int(batch_size)

        path = Path(ckpt_path)
        if not path.exists():
            raise FileNotFoundError(f"ReID checkpoint not found: {path} (run tools/train_reid.py first)")
        ckpt: Any = torch.load(path, map_location="cpu")
        state_dict = ckpt["state_dict"] if isinstance(ckpt, Mapping) and "state_dict" in ckpt else ckpt
        meta: Mapping[str, Any] = ckpt.get("meta", {}) if isinstance(ckpt, Mapping) else {}

        num_classes = num_classes or int(meta.get("num_classes", state_dict["classifier.weight"].shape[0]))
        embedding_dim = embedding_dim or int(
            meta.get("embedding_dim", state_dict["bnneck.weight"].shape[0])
        )
        self.img_size = int(img_size or meta.get("img_size", 224))
        self.embedding_dim = embedding_dim
        self.class_names: list[str] = [str(name) for name in meta.get("classes", [])]

        self.model = ResNet18Embedder(num_classes=num_classes, embedding_dim=embedding_dim)
        self.model.load_state_dict(state_dict)
        self.model.eval().to(self.device)

    @classmethod
    def from_config(
        cls,
        config: AppConfig | None = None,
        ckpt_path: str | Path | None = None,
        device: str | None = None,
        batch_size: int | None = None,
    ) -> "ReIDExtractor":
        """从项目配置构造特征提取器（权重路径默认 ``paths.reid_ckpt``）。"""
        app = config if config is not None else load_app_config()
        path = resolve_path(ckpt_path) if ckpt_path is not None else app.paths.reid_ckpt
        return cls(
            ckpt_path=path,
            device=device or app.reid.device,
            img_size=app.reid.img_size,
            batch_size=batch_size or app.reid.batch_size,
        )

    def class_name(self, class_id: int) -> str:
        """把类别索引转换为 SKU 名称（无类别表时退回 ``class_{id}``）。"""
        if 0 <= int(class_id) < len(self.class_names):
            return self.class_names[int(class_id)]
        return f"class_{int(class_id)}"

    # ------------------------------------------------------------ inference
    def _to_tensor(self, crops: Sequence[np.ndarray], input_bgr: bool) -> torch.Tensor:
        import cv2

        batch = np.empty((len(crops), self.img_size, self.img_size, 3), dtype=np.float32)
        for i, crop in enumerate(crops):
            if crop.ndim == 2:
                crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
            resized = cv2.resize(crop, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            rgb = resized[:, :, ::-1] if input_bgr else resized
            batch[i] = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(batch.transpose(0, 3, 1, 2)).contiguous()

    @torch.inference_mode()
    def extract(self, images: Sequence[np.ndarray], input_bgr: bool = True) -> np.ndarray:
        """Extract features for already-cropped product images."""
        if not images:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        outputs: list[np.ndarray] = []
        for start in range(0, len(images), self.batch_size):
            chunk = images[start : start + self.batch_size]
            tensor = self._to_tensor(chunk, input_bgr).to(self.device)
            feats = F.normalize(self.model.forward_features(tensor), dim=1)
            outputs.append(feats.float().cpu().numpy())
        return np.concatenate(outputs, axis=0).astype(np.float32)

    def extract_from_boxes(
        self, image: np.ndarray, boxes: np.ndarray, input_bgr: bool = True
    ) -> np.ndarray:
        """Crop ``boxes`` (N, 4) in xyxy pixel format from one image, then embed."""
        if len(boxes) == 0:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        h, w = image.shape[:2]
        crops: list[np.ndarray] = []
        for x1, y1, x2, y2 in np.asarray(boxes, dtype=np.float32):
            xi1, yi1 = int(np.clip(x1, 0, w - 1)), int(np.clip(y1, 0, h - 1))
            xi2, yi2 = int(np.clip(x2, 0, w)), int(np.clip(y2, 0, h))
            if xi2 <= xi1 or yi2 <= yi1:
                xi1, yi1 = max(xi1 - 1, 0), max(yi1 - 1, 0)
                xi2, yi2 = min(xi1 + 2, w), min(yi1 + 2, h)
            crops.append(image[yi1:yi2, xi1:xi2])
        return self.extract(crops, input_bgr=input_bgr)

    def extract_from_detection(self, image: np.ndarray, detection: Any, input_bgr: bool = True) -> np.ndarray:
        """Convenience wrapper for ``models.detector.Detection``."""
        return self.extract_from_boxes(image, detection.boxes, input_bgr=input_bgr)

    @staticmethod
    def cosine_similarity(features_a: np.ndarray, features_b: np.ndarray) -> np.ndarray:
        """Pairwise cosine similarity for L2-normalized features."""
        return np.asarray(features_a, dtype=np.float32) @ np.asarray(features_b, dtype=np.float32).T
