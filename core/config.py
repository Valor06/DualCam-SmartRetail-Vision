"""项目统一配置与路径/设备解析。

设计要点
--------
* ``configs/retail_config.yaml`` 是唯一配置源，本模块负责读取并解析为
  带类型注解的 :class:`AppConfig`，其余模块通过 ``load_app_config()`` 获取
  路径、检测、ReID、跨视角匹配、交易状态机等参数，避免各脚本各写一套默认值。
* YAML 中的相对路径统一相对项目根目录解析，因此在 Windows 与 WSL2 下共用同一份配置。
* ``device: auto`` 会按 CUDA -> MPS -> CPU 的顺序自动探测可用设备。

兼容保留 :func:`load_config` / :func:`cfg_get`，便于临时读取未建模的配置项。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

# 项目根目录：core/config.py -> DualCam-SmartRetail-Vision/
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "retail_config.yaml"


# ---------------------------------------------------------------------------
# 基础读取工具
# ---------------------------------------------------------------------------
def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """读取 YAML 配置；文件不存在时返回空字典。"""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        return {}
    with cfg_path.open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp) or {}


def cfg_get(cfg: Mapping[str, Any], dotted_key: str, default: Any = None) -> Any:
    """读取嵌套配置，例如 ``cfg_get(cfg, "detector.conf_thres", 0.25)``。"""
    node: Any = cfg
    for key in dotted_key.split("."):
        if not isinstance(node, Mapping) or key not in node:
            return default
        node = node[key]
    return node


def resolve_path(value: str | Path, base: Path = PROJECT_ROOT) -> Path:
    """将配置中的相对路径解析为绝对路径。"""
    path = Path(value)
    return path if path.is_absolute() else (Path(base) / path).resolve()


def ensure_dir(path: str | Path) -> Path:
    """创建目录（含父目录）并返回 ``Path``。"""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def resolve_device(device: str | None = "auto") -> str:
    """解析推理/训练设备：``auto`` 时优先 CUDA，其次 Apple MPS，最后 CPU。"""
    if device and device.lower() not in ("auto", ""):
        return device
    try:
        import torch
    except ImportError:  # 未安装 torch 时只能使用 CPU
        return "cpu"
    if torch.cuda.is_available():
        return "cuda:0"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def describe_device(device: str | None = "auto") -> str:
    """返回带型号说明的设备字符串，便于日志输出。"""
    resolved = resolve_device(device)
    try:
        import torch
    except ImportError:
        return resolved
    if resolved.startswith("cuda") and torch.cuda.is_available():
        index = int(resolved.split(":")[1]) if ":" in resolved else 0
        return f"{resolved} ({torch.cuda.get_device_name(index)})"
    return resolved


def _section(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """安全取出子配置段；缺失或类型错误时返回空字典。"""
    value = raw.get(key, {})
    return value if isinstance(value, Mapping) else {}


# ---------------------------------------------------------------------------
# 类型化配置段
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PathsConfig:
    """所有输入/输出路径（已解析为绝对路径）。"""

    rpc_root: Path
    yolo_root: Path
    reid_root: Path
    crop_cache: Path
    pretrained_weights: Path
    detector_weights: Path
    reid_ckpt: Path
    outputs: Path

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "PathsConfig":
        return cls(
            rpc_root=resolve_path(raw.get("rpc_root", "datasets/RPC_raw")),
            yolo_root=resolve_path(raw.get("yolo_root", "datasets/processed/rpc_yolo")),
            reid_root=resolve_path(raw.get("reid_root", "datasets/processed/reid")),
            crop_cache=resolve_path(raw.get("crop_cache", "datasets/processed/rpc_crops")),
            pretrained_weights=resolve_path(raw.get("pretrained_weights", "../archive/yolov8n.pt")),
            detector_weights=resolve_path(
                raw.get("detector_weights", "outputs/detector/rpc_yolov8n_best.pt")
            ),
            reid_ckpt=resolve_path(raw.get("reid_ckpt", "outputs/reid/resnet18_rpc.pth")),
            outputs=resolve_path(raw.get("outputs", "outputs")),
        )


@dataclass(frozen=True)
class SynthesisConfig:
    """检测训练数据合成（单品白底图 -> 多商品拼贴图）参数。"""

    num_synthetic: int = 8000
    products_min: int = 6
    products_max: int = 14
    image_size: int = 1024
    jpeg_quality: int = 95
    real_train_ratio: float = 0.2
    link_mode: str = "hardlink"
    max_products: int = 0
    crop_cache_size: int = 320
    use_crop_cache: bool = True

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "SynthesisConfig":
        return cls(
            num_synthetic=int(raw.get("num_synthetic", 8000)),
            products_min=int(raw.get("products_min", 6)),
            products_max=int(raw.get("products_max", 14)),
            image_size=int(raw.get("image_size", 1024)),
            jpeg_quality=int(raw.get("jpeg_quality", 95)),
            real_train_ratio=float(raw.get("real_train_ratio", 0.2)),
            link_mode=str(raw.get("link_mode", "hardlink")),
            max_products=int(raw.get("max_products", 0)),
            crop_cache_size=int(raw.get("crop_cache_size", 320)),
            use_crop_cache=bool(raw.get("use_crop_cache", True)),
        )


@dataclass(frozen=True)
class DataConfig:
    """数据层通用参数。"""

    num_classes: int = 200
    min_box_size: float = 8.0
    synthesis: SynthesisConfig = field(default_factory=SynthesisConfig)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "DataConfig":
        return cls(
            num_classes=int(raw.get("num_classes", 200)),
            min_box_size=float(raw.get("min_box_size", 8.0)),
            synthesis=SynthesisConfig.from_mapping(_section(raw, "synthesis")),
        )


@dataclass(frozen=True)
class DetectionConfig:
    """YOLOv8 检测推理参数。"""

    backend: str = "auto"
    device: str = "auto"
    img_size: int = 640
    conf_thres: float = 0.25
    iou_thres: float = 0.45
    max_det: int = 100
    class_agnostic_nms: bool = False

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "DetectionConfig":
        return cls(
            backend=str(raw.get("backend", "auto")),
            device=str(raw.get("device", "auto")),
            img_size=int(raw.get("img_size", 640)),
            conf_thres=float(raw.get("conf_thres", 0.25)),
            iou_thres=float(raw.get("iou_thres", 0.45)),
            max_det=int(raw.get("max_det", 100)),
            class_agnostic_nms=bool(raw.get("class_agnostic_nms", False)),
        )


@dataclass(frozen=True)
class DetectorTrainConfig:
    """YOLOv8-nano 训练超参数。"""

    epochs: int = 50
    batch: int = 16
    imgsz: int = 640
    workers: int = 4
    patience: int = 20
    optimizer: str = "auto"
    lr0: float = 0.01
    device: str = "auto"
    cache: bool = False
    project: Path = field(default_factory=lambda: resolve_path("outputs/detector"))
    name: str = "rpc_yolov8n"

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "DetectorTrainConfig":
        return cls(
            epochs=int(raw.get("epochs", 50)),
            batch=int(raw.get("batch", 16)),
            imgsz=int(raw.get("imgsz", 640)),
            workers=int(raw.get("workers", 4)),
            patience=int(raw.get("patience", 20)),
            optimizer=str(raw.get("optimizer", "auto")),
            lr0=float(raw.get("lr0", 0.01)),
            device=str(raw.get("device", "auto")),
            cache=bool(raw.get("cache", False)),
            project=resolve_path(raw.get("project", "outputs/detector")),
            name=str(raw.get("name", "rpc_yolov8n")),
        )

    @property
    def run_dir(self) -> Path:
        """本次训练输出目录（ultralytics 会在此创建 weights/ 等）。"""
        return self.project / self.name


@dataclass(frozen=True)
class ReIDConfig:
    """ResNet-18 ReID 训练与验证参数。"""

    device: str = "auto"
    num_classes: int = 200
    embedding_dim: int = 512
    img_size: int = 224
    batch_size: int = 64
    epochs: int = 30
    lr: float = 3e-4
    weight_decay: float = 5e-4
    label_smoothing: float = 0.1
    num_workers: int = 8
    pretrained: bool = True
    val_camera: int = 3
    val_max_samples: int = 4000
    project: Path = field(default_factory=lambda: resolve_path("outputs/reid"))
    name: str = "resnet18_rpc"

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "ReIDConfig":
        return cls(
            device=str(raw.get("device", "auto")),
            num_classes=int(raw.get("num_classes", 200)),
            embedding_dim=int(raw.get("embedding_dim", 512)),
            img_size=int(raw.get("img_size", 224)),
            batch_size=int(raw.get("batch_size", 64)),
            epochs=int(raw.get("epochs", 30)),
            lr=float(raw.get("lr", 3e-4)),
            weight_decay=float(raw.get("weight_decay", 5e-4)),
            label_smoothing=float(raw.get("label_smoothing", 0.1)),
            num_workers=int(raw.get("num_workers", 8)),
            pretrained=bool(raw.get("pretrained", True)),
            val_camera=int(raw.get("val_camera", 3)),
            val_max_samples=int(raw.get("val_max_samples", 4000)),
            project=resolve_path(raw.get("project", "outputs/reid")),
            name=str(raw.get("name", "resnet18_rpc")),
        )


@dataclass(frozen=True)
class MatchingConfig:
    """双视角跨相机匹配权重与阈值。"""

    w_feat: float = 0.65
    w_cls: float = 0.20
    w_spatial: float = 0.15
    max_match_cost: float = 0.55
    occ_iou_thresh: float = 0.25
    occ_weight_factor: float = 0.35
    row_bands: tuple[tuple[float, float], ...] = ((0.0, 0.35), (0.35, 0.70), (0.70, 1.0))
    default_img_width: int = 1280
    default_img_height: int = 720

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "MatchingConfig":
        bands_raw: Sequence[Sequence[float]] = raw.get(
            "row_bands", [[0.0, 0.35], [0.35, 0.70], [0.70, 1.0]]
        )
        return cls(
            w_feat=float(raw.get("w_feat", 0.65)),
            w_cls=float(raw.get("w_cls", 0.20)),
            w_spatial=float(raw.get("w_spatial", 0.15)),
            max_match_cost=float(raw.get("max_match_cost", 0.55)),
            occ_iou_thresh=float(raw.get("occ_iou_thresh", 0.25)),
            occ_weight_factor=float(raw.get("occ_weight_factor", 0.35)),
            row_bands=tuple((float(lo), float(hi)) for lo, hi in bands_raw),
            default_img_width=int(raw.get("default_img_width", 1280)),
            default_img_height=int(raw.get("default_img_height", 720)),
        )

    @property
    def default_img_size(self) -> tuple[int, int]:
        """默认画面尺寸 ``(width, height)``，与 ``CrossViewMatcher.match`` 参数一致。"""
        return (self.default_img_width, self.default_img_height)


@dataclass(frozen=True)
class TransactionConfig:
    """交易状态机（拿取/放回判定）参数。"""

    missing_frames_thresh: int = 12
    reappear_frames_thresh: int = 6

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "TransactionConfig":
        return cls(
            missing_frames_thresh=int(raw.get("missing_frames_thresh", 12)),
            reappear_frames_thresh=int(raw.get("reappear_frames_thresh", 6)),
        )


@dataclass(frozen=True)
class AppConfig:
    """整个项目的类型化配置聚合。"""

    seed: int
    paths: PathsConfig
    data: DataConfig
    detection: DetectionConfig
    detector_train: DetectorTrainConfig
    reid: ReIDConfig
    matching: MatchingConfig
    transaction: TransactionConfig

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "AppConfig":
        project = _section(raw, "project")
        return cls(
            seed=int(project.get("seed", 42)),
            paths=PathsConfig.from_mapping(_section(raw, "paths")),
            data=DataConfig.from_mapping(_section(raw, "data")),
            detection=DetectionConfig.from_mapping(_section(raw, "detector")),
            detector_train=DetectorTrainConfig.from_mapping(_section(raw, "detector_train")),
            reid=ReIDConfig.from_mapping(_section(raw, "reid")),
            matching=MatchingConfig.from_mapping(_section(raw, "matching")),
            transaction=TransactionConfig.from_mapping(_section(raw, "transaction")),
        )


def load_app_config(path: str | Path | None = None) -> AppConfig:
    """读取 YAML 并返回 :class:`AppConfig`（缺失项使用内置默认值）。"""
    return AppConfig.from_mapping(load_config(path))
