"""Convert RPC COCO annotations to YOLOv8 format and generate the global config.

.. deprecated::
    检测数据请使用 ``tools/prepare_data.py --task detect``（train2019 拼贴合成 +
    val2019 场景划分）。本脚本仅保留作为“直接用 train2019 单图训练”的对照方案，
    其生成的配置字段是旧版结构，不要与新的 ``configs/retail_config.yaml`` 混用。

Layout produced under ``--out-root`` (default ``datasets/processed/rpc_yolo``):

    data.yaml                 # ultralytics dataset descriptor
    classes.txt               # 200 class names, index == YOLO class id
    images/train/*.jpg        # hard links (or symlinks / copies) of RPC train2019
    images/val/*.jpg          # RPC val2019 (official split) or a random train split
    labels/train/*.txt        # "cls cx cy w h" normalized to [0, 1]
    labels/val/*.txt

Usage
-----
    python tools/prepare_rpc_yolo.py
    python tools/prepare_rpc_yolo.py --link-mode symlink --val-strategy random --val-ratio 0.1
    python tools/prepare_rpc_yolo.py --max-images 500   # smoke test
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import DEFAULT_CONFIG_PATH, load_config, resolve_path  # noqa: E402

SPLITS = ("train2019", "val2019")


# ---------------------------------------------------------------- utilities
def _link_or_copy(src: Path, dst: Path, link_mode: str) -> None:
    """Create dst as a link to src, falling back to a copy when unsupported."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if link_mode in ("hardlink", "symlink"):
        try:
            if link_mode == "hardlink":
                os.link(src, dst)
            else:
                os.symlink(src, dst)
            return
        except (OSError, NotImplementedError):
            pass
    shutil.copy2(src, dst)


def _load_coco(json_path: Path) -> dict[str, Any]:
    with json_path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _build_class_table(categories: Iterable[dict[str, Any]]) -> tuple[list[str], dict[int, int]]:
    """Return (names ordered by YOLO index, coco category_id -> yolo index)."""
    ordered = sorted(categories, key=lambda c: c["id"])
    names = [str(c["name"]) for c in ordered]
    id_to_index = {int(c["id"]): idx for idx, c in enumerate(ordered)}
    return names, id_to_index


def _xywh_to_yolo(
    bbox: list[float], width: int, height: int, min_box_size: float
) -> tuple[float, float, float, float] | None:
    """COCO ``[x, y, w, h]`` (absolute) -> normalized ``(cx, cy, w, h)``."""
    x, y, w, h = (float(v) for v in bbox)
    if w < min_box_size or h < min_box_size:
        return None
    x1, y1 = max(x, 0.0), max(y, 0.0)
    x2, y2 = min(x + w, float(width)), min(y + h, float(height))
    if x2 - x1 < min_box_size or y2 - y1 < min_box_size:
        return None
    return (
        (x1 + x2) / 2.0 / width,
        (y1 + y2) / 2.0 / height,
        (x2 - x1) / width,
        (y2 - y1) / height,
    )


def _collect_split(
    coco: dict[str, Any],
    image_dir: Path,
    id_to_index: dict[int, int],
    min_box_size: float,
) -> tuple[list[dict[str, Any]], int, int]:
    """Return [(image_record, yolo_label_lines)], kept_images, skipped_images."""
    anns_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        anns_by_image[int(ann["image_id"])].append(ann)

    items: list[dict[str, Any]] = []
    missing = 0
    for image in tqdm(coco["images"], desc=f"scan {image_dir.name}", unit="img"):
        src = image_dir / image["file_name"]
        if not src.exists():
            missing += 1
            continue
        lines: list[str] = []
        for ann in anns_by_image.get(int(image["id"]), []):
            converted = _xywh_to_yolo(ann["bbox"], image["width"], image["height"], min_box_size)
            if converted is None:
                continue
            cx, cy, bw, bh = converted
            cls_idx = id_to_index.get(int(ann["category_id"]))
            if cls_idx is None:
                continue
            lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        if not lines:  # background / invalid annotation -> not usable for detection training
            continue
        items.append({"src": src, "stem": src.stem, "lines": lines})
    return items, len(items), missing


def _write_split(
    items: list[dict[str, Any]], out_root: Path, split: str, link_mode: str
) -> None:
    img_dir = out_root / "images" / split
    lbl_dir = out_root / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for item in tqdm(items, desc=f"write {split}", unit="img"):
        _link_or_copy(item["src"], img_dir / item["src"].name, link_mode)
        (lbl_dir / f"{item['stem']}.txt").write_text("\n".join(item["lines"]) + "\n", encoding="utf-8")


def _dump_yaml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        yaml.safe_dump(data, fp, allow_unicode=True, sort_keys=False)


# ------------------------------------------------------------------- config
def default_config(rpc_root: str | Path, yolo_root: str | Path, num_classes: int) -> dict[str, Any]:
    """Default ``configs/retail_config.yaml`` content (paths are project-relative)."""
    return {
        "project": {"name": "DualCam-SmartRetail-Vision", "seed": 42},
        "paths": {
            "rpc_root": Path(rpc_root).as_posix(),
            "yolo_root": Path(yolo_root).as_posix(),
            "detector_weights": "yolov8n.pt",
            "reid_ckpt": "outputs/reid/resnet18_rpc.pth",
            "outputs": "outputs",
        },
        "data": {
            "num_classes": num_classes,
            "train_split": "train2019",
            "val_split": "val2019",
            "min_box_size": 8,
        },
        "detector": {
            "backend": "auto",
            "device": "auto",
            "img_size": 640,
            "conf_thres": 0.25,
            "iou_thres": 0.45,
            "max_det": 100,
            "class_agnostic_nms": False,
        },
        "detector_train": {
            "model": "yolov8n.pt",
            "epochs": 50,
            "batch": 16,
            "imgsz": 640,
            "workers": 4,
            "patience": 20,
            "optimizer": "auto",
            "lr0": 0.01,
            "project": "outputs/detector",
            "name": "rpc_yolov8n",
        },
        "reid": {
            "backbone": "resnet18",
            "device": "auto",
            "num_classes": num_classes,
            "embedding_dim": 512,
            "img_size": 224,
            "batch_size": 64,
            "epochs": 30,
            "lr": 0.0003,
            "weight_decay": 0.0005,
            "label_smoothing": 0.1,
            "num_workers": 8,
            "val_max_samples": 4000,
            "project": "outputs/reid",
            "name": "resnet18_rpc",
        },
    }


# --------------------------------------------------------------------- main
def parse_args() -> argparse.Namespace:
    cfg = load_config() or {}
    defaults = cfg
    parser = argparse.ArgumentParser(description="RPC -> YOLOv8 conversion")
    parser.add_argument(
        "--rpc-root",
        default=defaults.get("paths", {}).get("rpc_root", "datasets/RPC_raw"),
        help="folder containing train2019/ val2019/ instances_*.json",
    )
    parser.add_argument(
        "--out-root",
        default=defaults.get("paths", {}).get("yolo_root", "datasets/processed/rpc_yolo"),
    )
    parser.add_argument("--config-out", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--link-mode", choices=("hardlink", "symlink", "copy"), default="hardlink")
    parser.add_argument(
        "--val-strategy",
        choices=("official", "random"),
        default="official",
        help="'official' uses val2019 annotations; 'random' splits train2019 by --val-ratio",
    )
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--min-box-size", type=float, default=float(cfg.get("data", {}).get("min_box_size", 8)))
    parser.add_argument("--max-images", type=int, default=0, help="limit per split (0 = all, for smoke tests)")
    parser.add_argument("--seed", type=int, default=int(cfg.get("project", {}).get("seed", 42)))
    parser.add_argument("--force", action="store_true", help="overwrite an existing retail_config.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rpc_root = resolve_path(args.rpc_root)
    out_root = resolve_path(args.out_root)
    config_out = Path(args.config_out)
    if not config_out.is_absolute():
        config_out = PROJECT_ROOT / config_out

    train_json = rpc_root / "instances_train2019.json"
    if not train_json.exists():
        raise FileNotFoundError(f"missing {train_json}")
    train_coco = _load_coco(train_json)
    class_names, id_to_index = _build_class_table(train_coco["categories"])
    print(f"[prepare] {len(class_names)} classes, rpc_root={rpc_root}")

    train_items, kept, missing = _collect_split(
        train_coco, rpc_root / "train2019", id_to_index, args.min_box_size
    )
    print(f"[prepare] train2019: usable={kept}, missing_on_disk={missing}")

    if args.val_strategy == "official":
        val_json = rpc_root / "instances_val2019.json"
        if not val_json.exists():
            raise FileNotFoundError(f"--val-strategy official requires {val_json}")
        val_items, val_kept, val_missing = _collect_split(
            _load_coco(val_json), rpc_root / "val2019", id_to_index, args.min_box_size
        )
        print(f"[prepare] val2019: usable={val_kept}, missing_on_disk={val_missing}")
    else:
        rng = random.Random(args.seed)
        shuffled = list(train_items)
        rng.shuffle(shuffled)
        n_val = max(1, int(len(shuffled) * args.val_ratio))
        val_items, train_items = shuffled[:n_val], shuffled[n_val:]
        print(f"[prepare] random split: train={len(train_items)}, val={len(val_items)}")

    if args.max_images > 0:
        train_items = train_items[: args.max_images]
        val_items = val_items[: args.max_images]
        print(f"[prepare] smoke test: capped at {args.max_images} images per split")

    _write_split(train_items, out_root, "train", args.link_mode)
    _write_split(val_items, out_root, "val", args.link_mode)

    (out_root / "classes.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")
    _dump_yaml(
        out_root / "data.yaml",
        {
            "path": out_root.as_posix(),
            "train": "images/train",
            "val": "images/val",
            "nc": len(class_names),
            "names": class_names,
        },
    )

    if config_out.exists() and not args.force:
        print(f"[prepare] keep existing config: {config_out} (use --force to regenerate)")
    else:
        rel_rpc = Path(os.path.relpath(rpc_root, PROJECT_ROOT)).as_posix()
        rel_yolo = Path(os.path.relpath(out_root, PROJECT_ROOT)).as_posix()
        _dump_yaml(config_out, default_config(rel_rpc, rel_yolo, len(class_names)))
        print(f"[prepare] wrote config: {config_out}")

    print(f"[prepare] done -> {out_root}")


if __name__ == "__main__":
    main()
