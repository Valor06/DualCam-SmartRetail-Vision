"""在 RPC train2019 多视角单品样本上训练 ResNet-18 ReID 特征提取器。

数据来源
--------
``tools/prepare_data.py --task reid`` 生成的 ``reid_manifest.json``：
每条记录包含图片路径、SKU 标签、camera 视角（0-3）与训练/验证划分。
默认留出 camera3 视角做验证，检验模型在未见视角上的 Rank-1 表现。

模型输出
--------
512 维 L2 归一化特征（BNNeck + 线性投影 + 分类头），
训练完成后保存 ``{"state_dict", "meta"}`` 到 ``paths.reid_ckpt``，
由 :class:`models.reid_extractor.ReIDExtractor` 直接加载。

用法
----
    python tools/prepare_data.py --task reid
    python tools/train_reid.py
    python tools/train_reid.py --epochs 3 --batch-size 32 --max-train-samples 5000 \
        --val-max-samples 500 --no-pretrained --device cpu   # 冒烟测试
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import (  # noqa: E402
    AppConfig,
    describe_device,
    load_app_config,
    resolve_device,
    resolve_path,
)
from models.reid_extractor import ResNet18Embedder  # noqa: E402


@dataclass(frozen=True)
class CropSample:
    """一条 ReID 训练样本：原图 + 单品框 + SKU 标签。"""

    image_path: Path
    box: tuple[float, float, float, float]  # x1, y1, x2, y2（像素）
    label: int
    camera: int = -1


class RPCReIDDataset(Dataset[tuple[torch.Tensor, int]]):
    """按需读取原图并裁剪单品区域，返回增强后的张量。"""

    def __init__(self, samples: Sequence[CropSample], transform: Any) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        import cv2
        from PIL import Image

        sample = self.samples[index]
        image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if image is None:
            image = np.zeros((256, 256, 3), dtype=np.uint8)
        h, w = image.shape[:2]
        x1, y1, x2, y2 = sample.box
        xi1, yi1 = int(np.clip(x1, 0, w - 1)), int(np.clip(y1, 0, h - 1))
        xi2, yi2 = int(np.clip(x2, 0, w)), int(np.clip(y2, 0, h))
        crop = image[yi1:yi2, xi1:xi2]
        if crop.size == 0:
            crop = image
        return self.transform(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))), sample.label


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """读取 prepare_data.py 生成的 ReID 样本清单。"""
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"未找到 ReID 清单：{manifest_path}\n请先运行：python tools/prepare_data.py --task reid"
        )
    with manifest_path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def build_samples(
    manifest: Mapping[str, Any],
    split: str,
    max_samples: int = 0,
    seed: int = 42,
) -> list[CropSample]:
    """从清单中取出指定 split 的样本，可按需随机抽样以控制训练/验证耗时。"""
    samples: list[CropSample] = []
    for record in manifest.get("records", []):
        if record.get("split") != split:
            continue
        image_path = resolve_path(record["path"])
        if not image_path.exists():
            continue
        x, y, w, h = (float(v) for v in record["bbox"])
        samples.append(
            CropSample(
                image_path=image_path,
                box=(x, y, x + w, y + h),
                label=int(record["label"]),
                camera=int(record.get("camera", -1)),
            )
        )
    if max_samples > 0 and len(samples) > max_samples:
        samples = random.Random(seed).sample(samples, max_samples)
    return samples


def build_transforms(img_size: int, train: bool) -> Any:
    """训练用随机裁剪/翻转/色彩抖动，验证用等比缩放。"""
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.75, 1.33)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                normalize,
            ]
        )
    return transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor(), normalize])


@torch.inference_mode()
def extract_features(
    model: nn.Module, loader: DataLoader[tuple[torch.Tensor, int]], device: str
) -> tuple[np.ndarray, np.ndarray]:
    """返回 L2 归一化特征与对应标签。"""
    model.eval()
    features: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        embedding = model.forward_features(images)
        features.append(F.normalize(embedding.float(), dim=1).cpu().numpy())
        labels.append(targets.numpy())
    return np.concatenate(features, axis=0), np.concatenate(labels, axis=0)


def rank1_accuracy(features: np.ndarray, labels: np.ndarray) -> float:
    """以验证集自身为底库计算 Rank-1 识别准确率。"""
    similarity = features @ features.T
    np.fill_diagonal(similarity, -np.inf)  # 排除自身
    predictions = labels[similarity.argmax(axis=1)]
    return float((predictions == labels).mean())


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: str,
) -> float:
    """训练一个 epoch，返回平均损失。"""
    model.train()
    total_loss, total = 0.0, 0
    use_amp = device.startswith("cuda")
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda" if use_amp else "cpu", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.detach()) * targets.size(0)
        total += targets.size(0)
    return total_loss / max(total, 1)


def parse_args(config: AppConfig) -> argparse.Namespace:
    reid = config.reid
    parser = argparse.ArgumentParser(description="在 RPC train2019 多视角样本上训练 ResNet-18 ReID")
    parser.add_argument("--config", default=None)
    parser.add_argument("--manifest", default=str(config.paths.reid_root / "reid_manifest.json"))
    parser.add_argument("--ckpt", default=str(config.paths.reid_ckpt))
    parser.add_argument("--device", default=reid.device)
    parser.add_argument("--epochs", type=int, default=reid.epochs)
    parser.add_argument("--batch-size", type=int, default=reid.batch_size)
    parser.add_argument("--img-size", type=int, default=reid.img_size)
    parser.add_argument("--embedding-dim", type=int, default=reid.embedding_dim)
    parser.add_argument("--lr", type=float, default=reid.lr)
    parser.add_argument("--weight-decay", type=float, default=reid.weight_decay)
    parser.add_argument("--label-smoothing", type=float, default=reid.label_smoothing)
    parser.add_argument("--num-workers", type=int, default=reid.num_workers)
    parser.add_argument("--val-max-samples", type=int, default=reid.val_max_samples)
    parser.add_argument("--max-train-samples", type=int, default=0, help="训练样本上限（0=全部）")
    parser.add_argument("--no-pretrained", action="store_true", help="不使用 ImageNet 预训练权重")
    parser.add_argument("--seed", type=int, default=config.seed)
    return parser.parse_args()


def main() -> None:
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", default=None)
    known, _ = bootstrap.parse_known_args()
    config = load_app_config(known.config)
    args = parse_args(config)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    manifest = load_manifest(resolve_path(args.manifest))
    ckpt_path = resolve_path(args.ckpt)

    classes = manifest.get("classes", [])
    class_names = [str(item["sku_name"]) for item in classes]
    num_classes = len(class_names)
    if num_classes == 0:
        raise RuntimeError("清单中没有类别信息，请重新运行 tools/prepare_data.py --task reid")

    train_samples = build_samples(manifest, "train", args.max_train_samples, args.seed)
    val_samples = build_samples(manifest, "val", args.val_max_samples, args.seed)
    print(
        f"[reid] 设备={describe_device(device)}，train={len(train_samples)}，"
        f"val={len(val_samples)}，classes={num_classes}"
    )
    if not train_samples or not val_samples:
        raise RuntimeError("训练或验证样本为空，请检查 reid_manifest.json 的 split 字段")
    if len({sample.label for sample in train_samples}) < 2:
        raise RuntimeError("训练样本类别数不足，无法训练分类模型")

    pin_memory = device.startswith("cuda")
    train_loader = DataLoader(
        RPCReIDDataset(train_samples, build_transforms(args.img_size, train=True)),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        RPCReIDDataset(val_samples, build_transforms(args.img_size, train=False)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
    )

    pretrained = config.reid.pretrained and not args.no_pretrained
    try:
        model = ResNet18Embedder(
            num_classes=num_classes, embedding_dim=args.embedding_dim, pretrained=pretrained
        )
    except Exception as exc:  # 离线环境：自动退回随机初始化
        print(f"[reid] 预训练权重不可用（{exc}），改为从头训练")
        model = ResNet18Embedder(
            num_classes=num_classes, embedding_dim=args.embedding_dim, pretrained=False
        )
    model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=pin_memory)

    meta: dict[str, Any] = {
        "backbone": "resnet18",
        "num_classes": num_classes,
        "embedding_dim": args.embedding_dim,
        "img_size": args.img_size,
        "val_camera": manifest.get("meta", {}).get("val_camera"),
        "classes": class_names,
        "class_map": classes,
    }
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    best_rank1 = -1.0

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        features, labels = extract_features(model, val_loader, device)
        rank1 = rank1_accuracy(features, labels)
        scheduler.step()

        record = {"state_dict": model.state_dict(), "meta": {**meta, "epoch": epoch, "rank1": rank1}}
        if rank1 > best_rank1:
            best_rank1 = rank1
            torch.save(record, ckpt_path)
        torch.save(record, ckpt_path.with_name(f"{ckpt_path.stem}_last{ckpt_path.suffix}"))
        print(
            f"[reid] epoch {epoch}/{args.epochs} loss={loss:.4f} rank1={rank1:.4f} "
            f"best={best_rank1:.4f} ({time.time() - start:.1f}s)"
        )

    print(f"[reid] 最佳 Rank-1={best_rank1:.4f}，权重 -> {ckpt_path}")


if __name__ == "__main__":
    main()
