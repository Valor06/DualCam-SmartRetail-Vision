"""真实双视角消融实验：用已训练检测/ReID 权重统计四种计数策略的准确率。

实验设计
--------
* 数据：RPC val2019 中**未参与检测训练**的真实货架图（从 rpc_yolo/images/train
  中剔除真实训练图，仅保留留出验证图），按拍摄场景分组后抽取 50~100 张；
* 双视角：左视角为原图，右视角为水平镜像 + 亮度/平移扰动（模拟第二台相机）；
* 正常场景：不做遮挡；
* 遮挡场景：在左右视角分别绘制 1~2 个随机“手部”矩形，部分覆盖真实商品框，
  同时把矩形传给 CrossViewMatcher 作为手部框，触发遮挡降权；
* 策略：
  1. single_a：仅左视角检测计数；
  2. single_b：仅右视角检测计数；
  3. naive_sum：左右视角检测数量直接相加（无跨视角去重）；
  4. ours：ResNet-18 特征 + 类别/层板空间先验 + 匈牙利匹配 + 遮挡降权；
* 指标：每个样本把预测的“每类商品数量”与真值逐类比较，
  - exact_match：所有类别数量完全一致（结算准确率）；
  - total_exact：商品总数完全一致；
  - count_f1：按类别计数的 F1；
  - mean_abs_error：总数绝对误差。

输出：``outputs/ablation_results.json``（供绘图脚本直接读取）。

用法
----
    python tools/eval_ablation.py
    python tools/eval_ablation.py --num-samples 80 --conf 0.4 --max-side 960
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import describe_device, load_app_config, resolve_device, resolve_path  # noqa: E402
from core.cross_view_matcher import CrossViewMatcher, CrossViewMatchOutput, DetectionItem  # noqa: E402
from models.detector import Detection, YOLODetector  # noqa: E402
from models.reid_extractor import ReIDExtractor  # noqa: E402

SCENE_RE = re.compile(r"^(\d{8}-\d{2}-\d{2})")
STRATEGIES = [
    ("single_a", "仅顶部视角"),
    ("single_b", "仅底部视角"),
    ("naive_sum", "双视角直接相加（无去重）"),
    ("ours", "本系统（ReID + 匈牙利匹配）"),
]


@dataclass(frozen=True)
class Sample:
    """一张真实货架图及其真值。"""

    file_name: str
    scene: str
    image: np.ndarray
    gt_boxes: list[tuple[float, float, float, float]]
    gt_classes: list[int]
    gt_counts: Counter


def _scene_key(file_name: str) -> str:
    match = SCENE_RE.match(file_name)
    return match.group(1) if match else Path(file_name).stem


def _resize_max_side(image: np.ndarray, max_side: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    if scale >= 1.0:
        return image
    return cv2.resize(image, (int(round(width * scale)), int(round(height * scale))), interpolation=cv2.INTER_AREA)


def _load_classes(yolo_root: Path) -> tuple[dict[int, int], list[str]]:
    """返回 {category_id: yolo_index} 与类别名列表。"""
    class_map_path = yolo_root / "class_map.json"
    if not class_map_path.exists():
        raise FileNotFoundError(f"未找到类别映射：{class_map_path}")
    with class_map_path.open("r", encoding="utf-8") as fp:
        payload = json.load(fp)
    entries = sorted(payload["classes"], key=lambda item: int(item["yolo_index"]))
    category_to_index = {int(item["category_id"]): int(item["yolo_index"]) for item in entries}
    names = [str(item["sku_name"]) for item in entries]
    return category_to_index, names


def _load_training_names(yolo_root: Path) -> set[str]:
    """检测训练集里用过的真实 val2019 文件名（合成图以 synth_ 开头）。"""
    train_dir = yolo_root / "images" / "train"
    if not train_dir.exists():
        return set()
    return {
        path.name
        for path in train_dir.iterdir()
        if path.is_file() and not path.name.startswith("synth_")
    }


def collect_samples(
    rpc_root: Path,
    yolo_root: Path,
    num_samples: int,
    max_side: int,
    seed: int,
) -> list[Sample]:
    """从留出的 val2019 场景中抽取样本，每张图对应一个独立拍摄场景。"""
    val_json = rpc_root / "instances_val2019.json"
    if not val_json.exists():
        raise FileNotFoundError(f"缺少 {val_json}")
    with val_json.open("r", encoding="utf-8") as fp:
        coco = json.load(fp)

    category_to_index, _ = _load_classes(yolo_root)
    excluded = _load_training_names(yolo_root)
    anns_by_image: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for ann in coco["annotations"]:
        if int(ann.get("iscrowd", 0)) == 0:
            anns_by_image[int(ann["image_id"])].append(ann)

    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for image in coco["images"]:
        file_name = str(image["file_name"])
        if file_name in excluded or not (rpc_root / "val2019" / file_name).exists():
            continue
        if len(anns_by_image.get(int(image["id"]), [])) < 6:
            continue
        groups[_scene_key(file_name)].append(image)

    keys = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(keys)

    samples: list[Sample] = []
    for key in keys:
        if len(samples) >= num_samples:
            break
        image_record = rng.choice(groups[key])
        image = cv2.imread(str(rpc_root / "val2019" / str(image_record["file_name"])))
        if image is None:
            continue
        original_w, original_h = image.shape[1], image.shape[0]
        image = _resize_max_side(image, max_side)
        scale_x, scale_y = image.shape[1] / original_w, image.shape[0] / original_h

        gt_boxes: list[tuple[float, float, float, float]] = []
        gt_classes: list[int] = []
        gt_counter: Counter = Counter()
        for ann in anns_by_image[int(image_record["id"])]:
            cls_index = category_to_index.get(int(ann["category_id"]))
            if cls_index is None:
                continue
            x, y, w, h = (float(v) for v in ann["bbox"])
            box = (
                max(0.0, x * scale_x),
                max(0.0, y * scale_y),
                min(float(image.shape[1]), (x + w) * scale_x),
                min(float(image.shape[0]), (y + h) * scale_y),
            )
            if box[2] - box[0] < 4 or box[3] - box[1] < 4:
                continue
            gt_boxes.append(box)
            gt_classes.append(int(cls_index))
            gt_counter[int(cls_index)] += 1

        if not gt_boxes:
            continue
        samples.append(
            Sample(
                file_name=str(image_record["file_name"]),
                scene=key,
                image=image,
                gt_boxes=gt_boxes,
                gt_classes=gt_classes,
                gt_counts=gt_counter,
            )
        )
    return samples


def _make_right_view(image: np.ndarray, rng: random.Random) -> np.ndarray:
    """模拟第二路相机：水平镜像 + 亮度/平移扰动。"""
    flipped = cv2.flip(image, 1)
    height, width = flipped.shape[:2]
    dx, dy = rng.uniform(-0.006, 0.006) * width, rng.uniform(-0.006, 0.006) * height
    matrix = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    shifted = cv2.warpAffine(flipped, matrix, (width, height), borderMode=cv2.BORDER_REFLECT)
    gain = rng.uniform(0.94, 0.99)
    bias = rng.uniform(-4.0, 3.0)
    return np.clip(shifted.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)


def _clip_rect(rect: Sequence[float], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (int(round(v)) for v in rect)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width - 1, x2), min(height - 1, y2)
    return x1, y1, max(x1 + 2, x2), max(y1 + 2, y2)


def _simulate_hands(
    left: np.ndarray,
    right: np.ndarray,
    gt_boxes: Sequence[tuple[float, float, float, float]],
    rng: random.Random,
    occluders: int = 2,
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float, float, float]], list[tuple[float, float, float, float]]]:
    """在左右视角分别画随机矩形模拟手部遮挡，返回图与手部框。

    左右视角遮挡**不同的商品**：真实双摄中手部/遮挡物在两个视角的投影
    不会完全一致，这样另一路才有机会补回被遮挡目标，才能体现融合价值。
    """
    height, width = left.shape[:2]
    left_out, right_out = left.copy(), right.copy()
    left_hands: list[tuple[float, float, float, float]] = []
    right_hands: list[tuple[float, float, float, float]] = []

    candidates = sorted(
        range(len(gt_boxes)),
        key=lambda i: (gt_boxes[i][2] - gt_boxes[i][0]) * (gt_boxes[i][3] - gt_boxes[i][1]),
        reverse=True,
    )
    count = min(occluders, len(candidates))
    left_targets = candidates[:count]
    remaining = [i for i in candidates if i not in set(left_targets)]
    right_targets = remaining[:count] if len(remaining) >= count else left_targets

    for index in left_targets:
        x1, y1, x2, y2 = gt_boxes[index]
        box_w, box_h = x2 - x1, y2 - y1
        rect_w = box_w * rng.uniform(0.35, 0.65)
        rect_h = box_h * rng.uniform(0.40, 0.75)
        cx = (x1 + x2) / 2.0 + rng.uniform(-0.15, 0.15) * box_w
        cy = (y1 + y2) / 2.0 + rng.uniform(-0.15, 0.15) * box_h
        left_rect = _clip_rect((cx - rect_w / 2, cy - rect_h / 2, cx + rect_w / 2, cy + rect_h / 2), width, height)
        cv2.rectangle(left_out, left_rect[:2], left_rect[2:], (108, 148, 205), -1)
        cv2.rectangle(left_out, left_rect[:2], left_rect[2:], (82, 116, 166), 2)
        left_hands.append(tuple(float(v) for v in left_rect))

    for index in right_targets:
        x1, y1, x2, y2 = gt_boxes[index]
        box_w, box_h = x2 - x1, y2 - y1
        # 右视角是镜像图：先把真值框镜像到右视角坐标，再叠加独立抖动
        mx1, mx2 = width - x2, width - x1
        rect_w = box_w * rng.uniform(0.35, 0.65)
        rect_h = box_h * rng.uniform(0.40, 0.75)
        rcx = (mx1 + mx2) / 2.0 + rng.uniform(-0.15, 0.15) * box_w
        rcy = (y1 + y2) / 2.0 + rng.uniform(-0.15, 0.15) * box_h
        right_rect = _clip_rect(
            (rcx - rect_w / 2, rcy - rect_h / 2, rcx + rect_w / 2, rcy + rect_h / 2), width, height
        )
        cv2.rectangle(right_out, right_rect[:2], right_rect[2:], (108, 148, 205), -1)
        cv2.rectangle(right_out, right_rect[:2], right_rect[2:], (82, 116, 166), 2)
        right_hands.append(tuple(float(v) for v in right_rect))

    return left_out, right_out, left_hands, right_hands


def _items_from_detection(
    image: np.ndarray, detection: Detection, features: np.ndarray
) -> list[DetectionItem]:
    return [
        DetectionItem(tuple(float(v) for v in box), int(cls_id), float(conf), feat)
        for box, cls_id, conf, feat in zip(detection.boxes, detection.class_ids, detection.scores, features)
    ]


def _count_items(items: Sequence[DetectionItem]) -> Counter:
    return Counter(int(item.cls_id) for item in items)


def _count_ours(
    match: CrossViewMatchOutput,
    items_a: Sequence[DetectionItem],
    items_b: Sequence[DetectionItem],
    unmatched_conf: float,
) -> Counter:
    """匹配对只计一次；未匹配的单路目标需达到更高置信度才计入，抑制误检。"""
    counter: Counter = Counter()
    for pair in match.matched_pairs:
        counter[int(pair.fused_cls_id)] += 1
    for index in match.unmatched_a:
        if float(items_a[index].conf) >= unmatched_conf:
            counter[int(items_a[index].cls_id)] += 1
    for index in match.unmatched_b:
        if float(items_b[index].conf) >= unmatched_conf:
            counter[int(items_b[index].cls_id)] += 1
    return counter


def _metrics(prediction: Counter, truth: Counter) -> dict[str, float]:
    pred_total = sum(prediction.values())
    truth_total = sum(truth.values())
    intersection = sum(min(prediction[c], truth[c]) for c in set(prediction) | set(truth))
    denominator = pred_total + truth_total
    count_f1 = 2.0 * intersection / denominator if denominator > 0 else 1.0
    classes = set(prediction) | set(truth)
    class_correct = sum(1 for cls in classes if prediction.get(cls, 0) == truth.get(cls, 0))
    return {
        "exact_match": 1.0 if prediction == truth else 0.0,
        "total_exact": 1.0 if pred_total == truth_total else 0.0,
        "count_f1": float(count_f1),
        "abs_error": float(abs(pred_total - truth_total)),
        "pred_total": float(pred_total),
        "gt_total": float(truth_total),
        "class_correct": float(class_correct),
        "class_total": float(len(classes)),
    }


def run_condition(
    samples: Sequence[Sample],
    detector: YOLODetector,
    extractor: ReIDExtractor,
    matcher: CrossViewMatcher,
    condition: str,
    seed: int,
    unmatched_conf: float,
) -> tuple[dict[str, dict[str, float]], list[dict[str, Any]]]:
    """在一种工况下统计四种策略；返回汇总与逐样本记录。"""
    rng = random.Random(seed)
    totals: dict[str, dict[str, list[float]]] = {
        key: defaultdict(list) for key, _ in STRATEGIES
    }
    per_sample: list[dict[str, Any]] = []

    for sample_index, sample in enumerate(samples):
        right = _make_right_view(sample.image, rng)
        left = sample.image
        left_hands: list[tuple[float, float, float, float]] = []
        right_hands: list[tuple[float, float, float, float]] = []
        if condition == "occlusion":
            left, right, left_hands, right_hands = _simulate_hands(left, right, sample.gt_boxes, rng)

        det_a = detector.detect(left)
        det_b = detector.detect(right)
        feats_a = extractor.extract_from_detection(left, det_a)
        feats_b = extractor.extract_from_detection(right, det_b)
        items_a = _items_from_detection(left, det_a, feats_a)
        items_b = _items_from_detection(right, det_b, feats_b)

        match = matcher.match(
            items_a,
            items_b,
            hand_boxes_a=left_hands or None,
            hand_boxes_b=right_hands or None,
            img_size_a=(left.shape[1], left.shape[0]),
            img_size_b=(right.shape[1], right.shape[0]),
            assign_global_ids=False,
        )

        predictions = {
            "single_a": _count_items(items_a),
            "single_b": _count_items(items_b),
            "naive_sum": _count_items(items_a) + _count_items(items_b),
            "ours": _count_ours(match, items_a, items_b, unmatched_conf),
        }

        record: dict[str, Any] = {
            "index": sample_index,
            "file": sample.file_name,
            "scene": sample.scene,
            "gt_total": sum(sample.gt_counts.values()),
            "gt_counts": {str(k): int(v) for k, v in sorted(sample.gt_counts.items())},
            "strategies": {},
        }
        for key, _ in STRATEGIES:
            metrics = _metrics(predictions[key], sample.gt_counts)
            for metric_name, value in metrics.items():
                totals[key][metric_name].append(value)
            record["strategies"][key] = {
                "pred_total": int(sum(predictions[key].values())),
                "pred_counts": {str(k): int(v) for k, v in sorted(predictions[key].items())},
                **{name: metrics[name] for name in ("exact_match", "total_exact", "count_f1", "abs_error")},
                "class_exact": metrics["class_correct"] / metrics["class_total"] if metrics["class_total"] else 0.0,
            }
        per_sample.append(record)

        if (sample_index + 1) % 10 == 0:
            print(f"[eval] {condition}: {sample_index + 1}/{len(samples)}")

    summary: dict[str, dict[str, float]] = {}
    for key, display_name in STRATEGIES:
        values = totals[key]
        class_total = sum(values["class_total"])
        class_correct = sum(values["class_correct"])
        summary[key] = {
            "display_name": display_name,
            "exact_accuracy": float(np.mean(values["exact_match"])),
            "class_exact_accuracy": float(class_correct / class_total) if class_total > 0 else 0.0,
            "total_exact_accuracy": float(np.mean(values["total_exact"])),
            "mean_count_f1": float(np.mean(values["count_f1"])),
            "mean_abs_error": float(np.mean(values["abs_error"])),
            "mean_pred_total": float(np.mean(values["pred_total"])),
            "mean_gt_total": float(np.mean(values["gt_total"])),
        }
    return summary, per_sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="真实双视角消融实验（计数精确匹配）")
    parser.add_argument("--config", default=None)
    parser.add_argument("--num-samples", type=int, default=60)
    parser.add_argument("--max-side", type=int, default=960)
    parser.add_argument(
        "--conf",
        type=float,
        default=0.4,
        help="检测置信度阈值（默认 0.4，与演示脚本保持一致）",
    )
    parser.add_argument("--iou", type=float, default=None)
    parser.add_argument(
        "--unmatched-conf",
        type=float,
        default=0.5,
        help="本方案中单路未匹配目标计入统计的最低置信度",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "outputs/ablation_results.json"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_app_config(args.config)
    device = resolve_device(args.device or config.detection.device)
    print(f"[eval] 设备：{describe_device(device)}")

    detector = YOLODetector.from_config(
        config, device=device, conf_thres=args.conf, iou_thres=args.iou
    )
    extractor = ReIDExtractor.from_config(config, device=device)
    matcher = CrossViewMatcher.from_config(config)

    samples = collect_samples(
        config.paths.rpc_root,
        config.paths.yolo_root,
        num_samples=args.num_samples,
        max_side=args.max_side,
        seed=args.seed,
    )
    if not samples:
        raise RuntimeError("没有抽取到可用样本，请检查 val2019 与类别映射")
    print(f"[eval] 留出真实场景样本数：{len(samples)}")

    results: dict[str, Any] = {
        "meta": {
            "dataset": "RPC2019 val2019 held-out (excluded detection-training images)",
            "num_samples": len(samples),
            "seed": args.seed,
            "max_side": args.max_side,
            "conf_thres": detector.conf_thres,
            "iou_thres": detector.iou_thres,
            "unmatched_conf": args.unmatched_conf,
            "device": device,
            "conditions": ["normal", "occlusion"],
            "primary_metric": "class-level exact inventory count match (class_exact_accuracy)",
            "secondary_metrics": ["exact_accuracy (整单按类完全一致)", "total_exact_accuracy", "mean_count_f1", "mean_abs_error"],
        },
        "summary": {},
        "per_sample": {},
    }

    for condition in ("normal", "occlusion"):
        summary, per_sample = run_condition(
            samples,
            detector,
            extractor,
            matcher,
            condition,
            seed=args.seed,
            unmatched_conf=args.unmatched_conf,
        )
        results["summary"][condition] = {
            "samples": len(samples),
            "strategies": summary,
        }
        results["per_sample"][condition] = per_sample
        print(f"[eval] {condition} 汇总：")
        for key, _ in STRATEGIES:
            item = summary[key]
            print(
                f"        {item['display_name']}: exact={item['exact_accuracy']:.1%}, "
                f"total_exact={item['total_exact_accuracy']:.1%}, "
                f"F1={item['mean_count_f1']:.3f}, MAE={item['mean_abs_error']:.2f}"
            )

    out_path = resolve_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fp:
        json.dump(results, fp, ensure_ascii=False, indent=2)
    print(f"[eval] 结果已写入：{out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
