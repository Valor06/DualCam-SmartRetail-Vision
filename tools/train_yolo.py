"""基于本地权重训练 YOLOv8-nano 检测器（RPC 货架多商品场景）。

流程
----
1. 读取 ``configs/retail_config.yaml`` 中的训练超参与路径；
2. 校验 ``tools/prepare_data.py --task detect`` 生成的 ``data.yaml``；
3. 加载本地 ``yolov8n.pt``（默认 ``../archive/yolov8n.pt``，不联网下载）开始训练；
   若该权重实际是 pose/seg 变体，会自动用同规模检测架构重建并迁移主干权重；
4. 训练结束后把 ``best.pt`` 复制到 ``paths.detector_weights``，
   供 ``models.detector.YOLODetector.from_config()`` 直接加载。

用法
----
    python tools/train_yolo.py
    python tools/train_yolo.py --epochs 80 --batch 8 --device 0
    python tools/train_yolo.py --epochs 1 --imgsz 320 --batch 4 --workers 0 \
        --project datasets/processed/_smoke_runs --name smoke --no-export  # 冒烟测试
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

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


def parse_args(config: AppConfig) -> argparse.Namespace:
    """命令行参数默认值全部来自配置文件，便于统一管理。"""
    train = config.detector_train
    parser = argparse.ArgumentParser(description="训练 YOLOv8-nano（RPC 检测）")
    parser.add_argument("--config", default=None, help="配置文件路径")
    parser.add_argument("--data", default=str(config.paths.yolo_root / "data.yaml"))
    parser.add_argument("--weights", default=str(config.paths.pretrained_weights))
    parser.add_argument("--epochs", type=int, default=train.epochs)
    parser.add_argument("--batch", type=int, default=train.batch)
    parser.add_argument("--imgsz", type=int, default=train.imgsz)
    parser.add_argument("--workers", type=int, default=train.workers)
    parser.add_argument("--patience", type=int, default=train.patience)
    parser.add_argument("--optimizer", default=train.optimizer)
    parser.add_argument("--lr0", type=float, default=train.lr0)
    parser.add_argument("--device", default=train.device)
    parser.add_argument("--project", default=str(train.project))
    parser.add_argument("--name", default=train.name)
    parser.add_argument("--seed", type=int, default=config.seed)
    parser.add_argument("--cache", action="store_true", help="缓存图片到内存/磁盘以加速（需要更大内存）")
    parser.add_argument(
        "--export-to",
        default=str(config.paths.detector_weights),
        help="训练结束后 best.pt 的复制目标（推理默认权重）",
    )
    parser.add_argument("--no-export", action="store_true", help="不复制 best.pt")
    return parser.parse_args()


def _check_dataset(data_yaml: Path) -> None:
    """训练前校验数据描述文件与训练图片目录。"""
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"未找到 {data_yaml}\n请先运行：python tools/prepare_data.py --task detect"
        )
    train_images = data_yaml.parent / "images" / "train"
    val_images = data_yaml.parent / "images" / "val"
    if not train_images.exists() or not any(train_images.iterdir()):
        raise RuntimeError(f"训练图片为空：{train_images}")
    if not val_images.exists() or not any(val_images.iterdir()):
        raise RuntimeError(f"验证图片为空：{val_images}")


def _build_model(weights: Path) -> Any:
    """加载本地权重；若权重实际是 pose/seg 变体，则重建检测架构并迁移主干权重。

    RPC 场景只需要检测头，而仓库里的 ``yolov8n.pt`` 可能是姿态模型，
    直接 ``model.train`` 会走 pose trainer 并报 ``kpt_shape`` 缺失。
    这里检测到非 detect 任务时，用同规模的 ``yolov8n.yaml`` 重建网络，
    再把可匹配的层（backbone/neck）权重迁移过来，检测头重新初始化。
    """
    from ultralytics import YOLO

    model = YOLO(str(weights))
    if model.task == "detect":
        return model

    yaml_file = str(getattr(model.model, "yaml", {}).get("yaml_file", "yolov8n.yaml"))
    arch = Path(yaml_file).name
    for suffix in ("-pose", "-seg", "-cls", "-obb"):
        arch = arch.replace(suffix, "")
    print(
        f"[train_yolo] 检测到权重任务类型={model.task}（{yaml_file}），"
        f"改用 {arch} 重建检测网络并迁移主干权重"
    )
    detection = YOLO(arch)
    detection.load(str(weights))
    return detection


def main() -> None:
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", default=None)
    known, _ = bootstrap.parse_known_args()
    config = load_app_config(known.config)
    args = parse_args(config)

    data_yaml = resolve_path(args.data)
    _check_dataset(data_yaml)

    weights = resolve_path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(
            f"未找到本地预训练权重：{weights}\n"
            "请确认 configs/retail_config.yaml 中 paths.pretrained_weights 指向 yolov8n.pt。"
        )

    device = resolve_device(args.device)
    project = resolve_path(args.project)
    print(f"[train_yolo] 权重={weights}")
    print(f"[train_yolo] 数据={data_yaml}")
    print(f"[train_yolo] 设备={describe_device(device)}，epochs={args.epochs}，imgsz={args.imgsz}")

    model = _build_model(weights)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        patience=args.patience,
        optimizer=args.optimizer,
        lr0=args.lr0,
        device=device,
        project=str(project),
        name=args.name,
        exist_ok=True,
        seed=args.seed,
        cache=bool(args.cache),
        verbose=True,
    )

    best = project / args.name / "weights" / "best.pt"
    print(f"[train_yolo] 最佳权重：{best}")
    if args.no_export or not best.exists():
        return
    target = resolve_path(args.export_to)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, target)
    print(f"[train_yolo] 已导出推理权重 -> {target}")


if __name__ == "__main__":
    main()
