"""RPC 数据准备：检测训练集合成 + ReID 多视角样本清单。

两件事
------
1. 检测（``--task detect``）
   * 把 ``train2019`` 的 53,739 张“单品白底图 + 单框”按 SKU 裁剪出来，
     通过前景抠图 + 网格排布拼贴成多商品图（模拟货架场景）；
   * 将 ``val2019`` 按“拍摄场景（时间前缀）”分组后划分：
     一部分真实图并入训练集（默认 20%），其余作为验证集，避免相邻帧泄漏；
   * 输出 YOLOv8 标准的 ``images/{train,val}``、``labels/{train,val}``、
     ``data.yaml``、``classes.txt`` 以及含中文名/条码的 ``class_map.json``。

2. ReID（``--task reid``）
   * 遍历 ``train2019`` 的全部单品框，按 ``category_id``（SKU）整理样本清单；
   * 从文件名解析 ``camera0-3`` 视角信息；
   * 留出指定相机视角（默认 camera3）作为验证集，检验跨视角泛化，
     其余写入训练清单，供 ``tools/train_reid.py`` 直接使用。

输出目录默认取自 ``configs/retail_config.yaml`` 的 ``paths.yolo_root`` /
``paths.reid_root``；路径均相对项目根目录。

用法
----
    python tools/prepare_data.py --task all
    python tools/prepare_data.py --task detect --num-synthetic 12000 --real-train-ratio 0.2
    python tools/prepare_data.py --task reid --val-camera 3
    python tools/prepare_data.py --task detect --num-synthetic 16 --max-products 60 \
        --max-real-images 40 --detect-out datasets/processed/_smoke  # 冒烟测试
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import cv2
import numpy as np
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:  # 允许直接 python tools/prepare_data.py 运行
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import (  # noqa: E402
    AppConfig,
    ensure_dir,
    load_app_config,
    resolve_path,
)

# 文件名形如 038900004095_camera0-13.jpg / 20180827-16-07-06-756.jpg
CAMERA_RE = re.compile(r"_camera(\d+)-")
SCENE_RE = re.compile(r"^(\d{8}-\d{2}-\d{2})")


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ClassInfo:
    """一个 SKU 类别的元数据（YOLO 类别索引与 COCO category_id 的映射）。"""

    yolo_index: int
    category_id: int
    sku_name: str
    supercategory: str
    name_zh: str
    barcode: int | None = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "yolo_index": self.yolo_index,
            "category_id": self.category_id,
            "sku_name": self.sku_name,
            "supercategory": self.supercategory,
            "name_zh": self.name_zh,
            "barcode": self.barcode,
        }


@dataclass(frozen=True)
class ProductRecord:
    """train2019 中的一个单品标注（一张图一个框）。"""

    ann_id: int
    image_path: Path
    bbox: Tuple[float, float, float, float]  # 绝对像素 xywh
    class_index: int


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2)


def _rel_to_project(path: Path) -> str:
    """尽量输出相对项目根目录的 POSIX 路径，保证配置/清单跨环境可迁移。"""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _link_or_copy(src: Path, dst: Path, link_mode: str) -> None:
    """把真实图片落盘到目标目录：优先硬链接，失败自动退回复制。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if link_mode in ("hardlink", "symlink"):
        try:
            if link_mode == "hardlink":
                dst.hardlink_to(src)
            else:
                dst.symlink_to(src)
            return
        except (OSError, NotImplementedError):
            pass
    shutil.copy2(src, dst)


def _build_class_table(coco: Mapping[str, Any]) -> List[ClassInfo]:
    """按 category_id 升序生成 YOLO 类别表，并融合中文名/条码。"""
    chinese: Dict[int, Mapping[str, Any]] = {}
    for row in coco.get("__raw_Chinese_name_df", []) or []:
        try:
            chinese[int(row["category_id"])] = row
        except (KeyError, TypeError, ValueError):
            continue

    ordered = sorted(coco["categories"], key=lambda c: int(c["id"]))
    classes: List[ClassInfo] = []
    for index, category in enumerate(ordered):
        cid = int(category["id"])
        extra = chinese.get(cid, {})
        barcode = extra.get("code")
        classes.append(
            ClassInfo(
                yolo_index=index,
                category_id=cid,
                sku_name=str(category["name"]),
                supercategory=str(category.get("supercategory", "")),
                name_zh=str(extra.get("name", "")),
                barcode=int(barcode) if barcode not in (None, "") else None,
            )
        )
    return classes


def _class_index_map(classes: Sequence[ClassInfo]) -> Dict[int, int]:
    return {info.category_id: info.yolo_index for info in classes}


def _xywh_to_yolo(
    bbox: Sequence[float], width: int, height: int, min_box_size: float
) -> Tuple[float, float, float, float] | None:
    """COCO 绝对 ``[x, y, w, h]`` -> YOLO 归一化 ``(cx, cy, w, h)``。"""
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


def _labels_for_images(
    coco: Mapping[str, Any],
    image_dir: Path,
    id_to_index: Mapping[int, int],
    min_box_size: float,
) -> List[Tuple[Path, str]]:
    """为一组 COCO 图片生成 (图片路径, YOLO 标签文本)；无有效框时文本为空。"""
    anns_by_image: Dict[int, List[Mapping[str, Any]]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        if int(ann.get("iscrowd", 0)) == 0:
            anns_by_image[int(ann["image_id"])].append(ann)

    items: List[Tuple[Path, str]] = []
    for image in tqdm(coco["images"], desc=f"标签转换 {image_dir.name}", unit="img"):
        src = image_dir / str(image["file_name"])
        if not src.exists():
            continue
        lines: List[str] = []
        for ann in anns_by_image.get(int(image["id"]), []):
            cls_index = id_to_index.get(int(ann["category_id"]))
            if cls_index is None:
                continue
            converted = _xywh_to_yolo(
                ann["bbox"], int(image["width"]), int(image["height"]), min_box_size
            )
            if converted is None:
                continue
            cx, cy, bw, bh = converted
            lines.append(f"{cls_index} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        items.append((src, "\n".join(lines)))
    return items


# ---------------------------------------------------------------------------
# 单品裁剪与拼贴合成
# ---------------------------------------------------------------------------
class ProductCropCache:
    """按标注裁剪单品图，并把缩放后的小图缓存到磁盘，供多次拼贴复用。

    缓存只存 RGB（白底），前景 alpha 在拼贴时实时计算，因此可用 JPEG 控制体积。
    """

    def __init__(self, cache_dir: Path | None, max_side: int) -> None:
        self.cache_dir = ensure_dir(cache_dir) if cache_dir is not None else None
        self.max_side = max(32, int(max_side))
        self.misses = 0

    def _resize(self, crop: np.ndarray) -> np.ndarray:
        h, w = crop.shape[:2]
        scale = self.max_side / max(h, w)
        if scale >= 1.0:
            return crop
        interp = cv2.INTER_AREA
        return cv2.resize(crop, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=interp)

    def get(self, record: ProductRecord) -> np.ndarray | None:
        """返回该单品裁剪后的 BGR 图像；读取失败返回 ``None``。"""
        cache_path = (
            self.cache_dir / f"ann{record.ann_id:07d}.jpg" if self.cache_dir is not None else None
        )
        if cache_path is not None and cache_path.exists():
            cached = cv2.imread(str(cache_path), cv2.IMREAD_COLOR)
            if cached is not None:
                return cached

        image = cv2.imread(str(record.image_path), cv2.IMREAD_COLOR)
        if image is None:
            return None
        h, w = image.shape[:2]
        x, y, bw, bh = record.bbox
        x1, y1 = int(np.clip(x, 0, w - 1)), int(np.clip(y, 0, h - 1))
        x2, y2 = int(np.clip(x + bw, x1 + 1, w)), int(np.clip(y + bh, y1 + 1, h))
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        crop = self._resize(crop)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(cache_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        self.misses += 1
        return crop

    def warm_up(self, records: Iterable[ProductRecord], desc: str = "构建裁剪缓存") -> None:
        """预先把所有用到的单品裁剪落盘（后续拼贴只读小图，显著提速）。"""
        if self.cache_dir is None:
            return
        for record in tqdm(list(records), desc=desc, unit="crop"):
            self.get(record)


def _product_alpha(crop_bgr: np.ndarray) -> np.ndarray:
    """估计单品前景 alpha（0-1），适配 RPC “灰色墙面 + 白色转盘”的拍摄环境。

    背景判定：低饱和（灰墙/白转盘）且亮度不低，并与图像边界连通；
    被商品包围的白色包装区域不与边界连通，会保留为前景。
    当画面没有明显中性背景时退回整块矩形贴图。
    """
    h, w = crop_bgr.shape[:2]
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    saturation, value = hsv[:, :, 1], hsv[:, :, 2]
    candidate = ((saturation < 40) & (value > 120)).astype(np.uint8)

    border = np.concatenate([candidate[0], candidate[-1], candidate[:, 0], candidate[:, -1]])
    if float(border.mean()) < 0.6:  # 边界大多不是中性背景 -> 不适合抠图
        return np.ones((h, w), dtype=np.float32)

    _, labels = cv2.connectedComponents(candidate, connectivity=4)
    border_labels = set(labels[0].tolist()) | set(labels[-1].tolist())
    border_labels |= set(labels[:, 0].tolist()) | set(labels[:, -1].tolist())
    border_labels.discard(0)
    background = np.isin(labels, list(border_labels)) if border_labels else np.zeros((h, w), bool)
    foreground = (~background).astype(np.uint8)

    num_fg, fg_labels, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
    if num_fg > 1:
        min_area = max(24, int(0.004 * h * w))
        keep = [i + 1 for i, area in enumerate(stats[1:, cv2.CC_STAT_AREA]) if area >= min_area]
        foreground = np.isin(fg_labels, keep).astype(np.uint8) if keep else np.zeros((h, w), np.uint8)

    area_ratio = float(foreground.mean())
    if area_ratio < 0.03 or area_ratio > 0.995:  # 前景几乎为空/几乎整幅 -> 退回矩形
        return np.ones((h, w), dtype=np.float32)
    return cv2.GaussianBlur(foreground * 255, (5, 5), 0).astype(np.float32) / 255.0


def _tighten(crop: np.ndarray, alpha: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """按 alpha 收紧外接框，使 YOLO 标签更贴合商品本体。"""
    ys, xs = np.nonzero(alpha > 0.2)
    if xs.size == 0:
        return crop, alpha
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    return crop[y1:y2, x1:x2], alpha[y1:y2, x1:x2]


def _make_background(size: int, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    """生成浅色货架背景：竖向渐变 + 随机层板横线 + 轻微噪声。"""
    # 以中性灰为主，仅叠加很小的通道偏移，避免出现明显色偏
    gray = float(rng.randint(198, 234))
    tint = np.array([rng.uniform(-2.5, 2.5) for _ in range(3)], dtype=np.float32)
    base = np.clip(gray + tint, 0, 255)
    gradient = np.linspace(-12.0, 12.0, size, dtype=np.float32)[:, None, None]
    canvas = np.clip(base[None, None, :] + gradient, 0, 255)
    canvas = np.repeat(canvas, size, axis=1)

    for _ in range(rng.randint(1, 3)):
        y = rng.randint(size // 7, max(size // 7 + 1, size - 8))
        thickness = rng.randint(3, 10)
        shade = float(rng.randint(110, 170))
        canvas[y : min(y + thickness, size), :, :] = shade
        if y + 1 < size:  # 层板顶部高光
            canvas[y, :, :] = min(255.0, shade + 55.0)

    noise = np_rng.normal(0.0, 2.5, size=(size, size, 1)).astype(np.float32)
    canvas = np.clip(canvas + noise, 0, 255)
    return canvas.astype(np.uint8)


def _paste(canvas: np.ndarray, crop: np.ndarray, alpha: np.ndarray, x: int, y: int) -> None:
    """alpha 混合贴图（原地修改 canvas）。"""
    h, w = crop.shape[:2]
    roi = canvas[y : y + h, x : x + w].astype(np.float32)
    a = alpha[:, :, None]
    blended = crop.astype(np.float32) * a + roi * (1.0 - a)
    canvas[y : y + h, x : x + w] = np.clip(blended, 0, 255).astype(np.uint8)


def _synthesize_images(
    records: Sequence[ProductRecord],
    cache: ProductCropCache,
    out_img_dir: Path,
    out_lbl_dir: Path,
    num_images: int,
    image_size: int,
    products_min: int,
    products_max: int,
    min_box_size: float,
    jpeg_quality: int,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> Tuple[int, int, Counter]:
    """拼贴生成多商品训练图；返回 (成功张数, 总框数, 每类框数统计)。"""
    ensure_dir(out_img_dir)
    ensure_dir(out_lbl_dir)
    if not records or num_images <= 0:
        return 0, 0, Counter()

    class_counter: Counter = Counter()
    written = 0
    total_boxes = 0

    for index in tqdm(range(num_images), desc="拼贴合成训练图", unit="img"):
        count = rng.randint(products_min, products_max)
        chosen = rng.sample(records, min(count, len(records)))

        cols = max(1, int(math.ceil(math.sqrt(len(chosen)))))
        rows = max(1, int(math.ceil(len(chosen) / cols)))
        cell_w, cell_h = image_size / cols, image_size / rows
        canvas = _make_background(image_size, rng, np_rng)
        lines: List[str] = []

        for slot, record in enumerate(chosen):
            raw = cache.get(record)
            if raw is None:
                continue
            row, col = divmod(slot, cols)
            cell_x, cell_y = col * cell_w, row * cell_h
            max_w = cell_w * 0.94
            max_h = cell_h * 0.94
            crop_h, crop_w = raw.shape[:2]
            scale = min(max_w / crop_w, max_h / crop_h) * rng.uniform(0.72, 0.98)
            new_w = max(8, int(round(crop_w * scale)))
            new_h = max(8, int(round(crop_h * scale)))
            if new_w >= crop_w or new_h >= crop_h:
                resized = raw
            else:
                resized = cv2.resize(raw, (new_w, new_h), interpolation=cv2.INTER_AREA)

            alpha = _product_alpha(resized)
            resized, alpha = _tighten(resized, alpha)
            gain = rng.uniform(0.92, 1.05)
            if abs(gain - 1.0) > 1e-3:
                resized = np.clip(resized.astype(np.float32) * gain, 0, 255).astype(np.uint8)

            ph, pw = resized.shape[:2]
            if pw >= cell_w - 2 or ph >= cell_h - 2:  # 防止越界
                factor = min((cell_w - 4) / pw, (cell_h - 4) / ph)
                pw, ph = max(8, int(pw * factor)), max(8, int(ph * factor))
                resized = cv2.resize(resized, (pw, ph), interpolation=cv2.INTER_AREA)
                alpha = cv2.resize(alpha, (pw, ph), interpolation=cv2.INTER_LINEAR)

            x = int(cell_x + rng.uniform(0.02, 0.12) * cell_w)
            y = int(cell_y + rng.uniform(0.02, 0.12) * cell_h)
            x = min(x, image_size - pw)
            y = min(y, image_size - ph)
            _paste(canvas, resized, alpha, x, y)

            if pw < min_box_size or ph < min_box_size:
                continue
            lines.append(
                f"{record.class_index} "
                f"{(x + pw / 2) / image_size:.6f} {(y + ph / 2) / image_size:.6f} "
                f"{pw / image_size:.6f} {ph / image_size:.6f}"
            )
            class_counter[record.class_index] += 1

        if not lines:
            continue
        stem = f"synth_{index:06d}"
        cv2.imwrite(
            str(out_img_dir / f"{stem}.jpg"),
            canvas,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
        )
        (out_lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        written += 1
        total_boxes += len(lines)

    return written, total_boxes, class_counter


# ---------------------------------------------------------------------------
# 检测数据集：val2019 场景级划分
# ---------------------------------------------------------------------------
def _scene_key(file_name: str) -> str:
    """取拍摄时间前缀作为场景分组键，避免同一场景的相邻帧跨 train/val。"""
    match = SCENE_RE.match(file_name)
    return match.group(1) if match else Path(file_name).stem


def _split_real_items(
    items: Sequence[Tuple[Path, str]],
    real_train_ratio: float,
    rng: random.Random,
    max_images: int = 0,
) -> Tuple[List[Tuple[Path, str]], List[Tuple[Path, str]]]:
    """按场景分组切分 val2019：一部分并入训练，其余做验证。"""
    groups: Dict[str, List[Tuple[Path, str]]] = defaultdict(list)
    for item in items:
        groups[_scene_key(item[0].name)].append(item)

    keys = sorted(groups)
    rng.shuffle(keys)
    target = int(len(items) * max(0.0, min(real_train_ratio, 1.0)))
    train_items: List[Tuple[Path, str]] = []
    for key in keys:
        if len(train_items) >= target:
            break
        train_items.extend(groups[key])

    train_paths = {path for path, _ in train_items}
    val_items = [item for item in items if item[0] not in train_paths]
    if max_images > 0:
        train_items = train_items[:max_images]
        val_items = val_items[:max_images]
    return train_items, val_items


def _write_real_split(
    items: Sequence[Tuple[Path, str]],
    split: str,
    out_root: Path,
    link_mode: str,
) -> int:
    """把真实 val2019 图片链接/复制到目标 split，并写入对应标签。"""
    img_dir = ensure_dir(out_root / "images" / split)
    lbl_dir = ensure_dir(out_root / "labels" / split)
    written = 0
    for src, text in tqdm(items, desc=f"写入真实图 {split}", unit="img"):
        _link_or_copy(src, img_dir / src.name, link_mode)
        (lbl_dir / f"{src.stem}.txt").write_text(text + ("\n" if text else ""), encoding="utf-8")
        written += 1
    return written


def _write_dataset_meta(
    out_root: Path, classes: Sequence[ClassInfo], extra: Mapping[str, Any]
) -> None:
    """导出 data.yaml、classes.txt、class_map.json 与准备摘要。"""
    ensure_dir(out_root)
    (out_root / "classes.txt").write_text(
        "\n".join(info.sku_name for info in classes) + "\n", encoding="utf-8"
    )
    _write_json(
        out_root / "class_map.json",
        {
            "num_classes": len(classes),
            "classes": [info.to_dict() for info in classes],
        },
    )
    data_yaml = {
        "path": out_root.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "nc": len(classes),
        "names": [info.sku_name for info in classes],
    }
    with (out_root / "data.yaml").open("w", encoding="utf-8") as fp:
        yaml.safe_dump(data_yaml, fp, allow_unicode=True, sort_keys=False)

    _write_json(out_root / "prepare_summary.json", dict(extra))


def _prepare_detect_dirs(out_root: Path, force: bool) -> None:
    """检查/清理检测数据集输出目录，避免新旧样本混在一起。"""
    existing = [
        out_root / "images" / "train",
        out_root / "images" / "val",
        out_root / "labels" / "train",
        out_root / "labels" / "val",
    ]
    non_empty = any(p.exists() and any(p.iterdir()) for p in existing)
    if non_empty and not force:
        raise RuntimeError(
            f"输出目录已存在数据：{out_root}\n"
            "如需重建请加 --force（会删除 images/labels 下的旧文件），或换一个输出目录。"
        )
    if force:
        for path in existing:
            if path.exists():
                shutil.rmtree(path)


# ---------------------------------------------------------------------------
# 主流程：检测
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DetectionOptions:
    num_synthetic: int
    products_min: int
    products_max: int
    image_size: int
    jpeg_quality: int
    real_train_ratio: float
    link_mode: str
    max_products: int
    max_real_images: int
    min_box_size: float
    crop_cache_size: int
    use_crop_cache: bool
    seed: int
    force: bool


def prepare_detection(
    rpc_root: Path,
    out_root: Path,
    crop_cache_dir: Path,
    options: DetectionOptions,
) -> Dict[str, Any]:
    """合成训练图 + 划分真实 val2019，生成完整 YOLO 数据集。"""
    train_json = rpc_root / "instances_train2019.json"
    val_json = rpc_root / "instances_val2019.json"
    for path in (train_json, val_json):
        if not path.exists():
            raise FileNotFoundError(f"缺少标注文件：{path}")

    train_coco = _read_json(train_json)
    classes = _build_class_table(train_coco)
    id_to_index = _class_index_map(classes)
    print(f"[detect] 类别数={len(classes)}，train2019 图片={len(train_coco['images'])}")

    _prepare_detect_dirs(out_root, options.force)

    # 1) 收集 train2019 单品标注
    images_by_id = {int(img["id"]): img for img in train_coco["images"]}
    records: List[ProductRecord] = []
    for ann in tqdm(train_coco["annotations"], desc="收集单品标注", unit="box"):
        image = images_by_id.get(int(ann["image_id"]))
        cls_index = id_to_index.get(int(ann["category_id"]))
        if image is None or cls_index is None:
            continue
        path = rpc_root / "train2019" / str(image["file_name"])
        if not path.exists():
            continue
        x, y, w, h = (float(v) for v in ann["bbox"])
        if w < options.min_box_size or h < options.min_box_size:
            continue
        records.append(
            ProductRecord(
                ann_id=int(ann["id"]),
                image_path=path,
                bbox=(x, y, w, h),
                class_index=cls_index,
            )
        )
    if not records:
        raise RuntimeError("train2019 中没有可用的单品标注")

    rng = random.Random(options.seed)
    if 0 < options.max_products < len(records):
        records = rng.sample(records, options.max_products)
    print(f"[detect] 参与合成的单品数={len(records)}")

    # 2) 裁剪缓存（可选）：把 2592x1944 大图裁成小图，避免拼贴时反复解码大图
    cache = ProductCropCache(
        crop_cache_dir if options.use_crop_cache else None,
        max_side=options.crop_cache_size,
    )
    if options.use_crop_cache:
        cache.warm_up(records)

    # 3) 拼贴合成多商品训练图
    synth_written, synth_boxes, class_counter = _synthesize_images(
        records=records,
        cache=cache,
        out_img_dir=out_root / "images" / "train",
        out_lbl_dir=out_root / "labels" / "train",
        num_images=options.num_synthetic,
        image_size=options.image_size,
        products_min=options.products_min,
        products_max=options.products_max,
        min_box_size=options.min_box_size,
        jpeg_quality=options.jpeg_quality,
        rng=rng,
        np_rng=np.random.default_rng(options.seed),
    )
    print(f"[detect] 合成图={synth_written} 张，框={synth_boxes} 个")

    # 4) val2019 真实图：场景级切分，一部分并入训练
    val_coco = _read_json(val_json)
    real_items = _labels_for_images(
        val_coco, rpc_root / "val2019", id_to_index, options.min_box_size
    )
    real_train, real_val = _split_real_items(
        real_items, options.real_train_ratio, rng, options.max_real_images
    )
    train_real = _write_real_split(real_train, "train", out_root, options.link_mode)
    val_real = _write_real_split(real_val, "val", out_root, options.link_mode)
    print(
        f"[detect] 真实图：train={train_real}（来自 val2019 的 {options.real_train_ratio:.0%} 场景），"
        f"val={val_real}"
    )

    # 5) 元数据
    summary = {
        "task": "detect",
        "rpc_root": _rel_to_project(rpc_root),
        "out_root": _rel_to_project(out_root),
        "num_classes": len(classes),
        "synthetic_images": synth_written,
        "synthetic_boxes": synth_boxes,
        "real_train_images": train_real,
        "real_val_images": val_real,
        "real_train_ratio": options.real_train_ratio,
        "image_size": options.image_size,
        "products_min": options.products_min,
        "products_max": options.products_max,
        "min_box_size": options.min_box_size,
        "seed": options.seed,
        "classes_without_synthetic_boxes": [
            info.sku_name
            for info in classes
            if class_counter.get(info.yolo_index, 0) == 0
        ],
    }
    _write_dataset_meta(out_root, classes, summary)
    print(f"[detect] 完成 -> {out_root}")
    return summary


# ---------------------------------------------------------------------------
# 主流程：ReID 样本清单
# ---------------------------------------------------------------------------
def prepare_reid(
    rpc_root: Path,
    reid_root: Path,
    val_camera: int,
    seed: int,
) -> Dict[str, Any]:
    """按 SKU 整理 train2019 多视角样本清单（含 camera 视角与训练/验证划分）。"""
    train_json = rpc_root / "instances_train2019.json"
    if not train_json.exists():
        raise FileNotFoundError(f"缺少标注文件：{train_json}")

    coco = _read_json(train_json)
    classes = _build_class_table(coco)
    id_to_index = _class_index_map(classes)
    images_by_id = {int(img["id"]): img for img in coco["images"]}

    records: List[Dict[str, Any]] = []
    camera_counts: Counter = Counter()
    for ann in tqdm(coco["annotations"], desc="整理 ReID 样本", unit="box"):
        image = images_by_id.get(int(ann["image_id"]))
        cls_index = id_to_index.get(int(ann["category_id"]))
        if image is None or cls_index is None:
            continue
        path = rpc_root / "train2019" / str(image["file_name"])
        if not path.exists():
            continue
        match = CAMERA_RE.search(str(image["file_name"]))
        camera = int(match.group(1)) if match else -1
        camera_counts[camera] += 1
        records.append(
            {
                "path": _rel_to_project(path),
                "category_id": int(ann["category_id"]),
                "label": cls_index,
                "camera": camera,
                "bbox": [float(v) for v in ann["bbox"]],
                "split": "train" if camera != val_camera else "val",
            }
        )

    # 若文件名里没有相机信息，按类别随机留出约 15% 作为验证集
    if val_camera not in camera_counts:
        rng = random.Random(seed)
        by_class: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for record in records:
            by_class[int(record["label"])].append(record)
        for items in by_class.values():
            rng.shuffle(items)
            holdout = max(1, int(len(items) * 0.15))
            for record in items[:holdout]:
                record["split"] = "val"
        print(f"[reid] 未发现 camera{val_camera} 视角，改用按类别 15% 随机留出验证集")

    # 按 (SKU, 相机视角, 路径) 排序，便于按类/按视角快速取样与排查
    records.sort(key=lambda r: (int(r["label"]), int(r["camera"]), str(r["path"])))
    split_counts = Counter(record["split"] for record in records)
    manifest = {
        "meta": {
            "source": _rel_to_project(train_json),
            "num_classes": len(classes),
            "num_records": len(records),
            "val_camera": val_camera,
            "seed": seed,
            "camera_counts": {str(k): v for k, v in sorted(camera_counts.items())},
            "split_counts": dict(split_counts),
        },
        "classes": [info.to_dict() for info in classes],
        "records": records,
    }
    ensure_dir(reid_root)
    manifest_path = reid_root / "reid_manifest.json"
    _write_json(manifest_path, manifest)
    print(
        f"[reid] 样本={len(records)}（train={split_counts.get('train', 0)}，"
        f"val={split_counts.get('val', 0)}），视角={dict(sorted(camera_counts.items()))}"
    )
    print(f"[reid] 清单 -> {manifest_path}")
    return manifest["meta"]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(config: AppConfig) -> argparse.Namespace:
    synth = config.data.synthesis
    parser = argparse.ArgumentParser(description="RPC 检测/ReID 数据准备")
    parser.add_argument("--config", default=None, help="配置文件路径（默认 configs/retail_config.yaml）")
    parser.add_argument("--task", choices=("detect", "reid", "all"), default="all")
    parser.add_argument("--rpc-root", default=str(config.paths.rpc_root))
    parser.add_argument("--detect-out", default=str(config.paths.yolo_root))
    parser.add_argument("--reid-out", default=str(config.paths.reid_root))
    parser.add_argument("--crop-cache", default=str(config.paths.crop_cache))

    # 检测相关
    parser.add_argument("--num-synthetic", type=int, default=synth.num_synthetic)
    parser.add_argument("--products-min", type=int, default=synth.products_min)
    parser.add_argument("--products-max", type=int, default=synth.products_max)
    parser.add_argument("--image-size", type=int, default=synth.image_size)
    parser.add_argument("--jpeg-quality", type=int, default=synth.jpeg_quality)
    parser.add_argument("--real-train-ratio", type=float, default=synth.real_train_ratio)
    parser.add_argument("--link-mode", choices=("hardlink", "symlink", "copy"), default=synth.link_mode)
    parser.add_argument("--max-products", type=int, default=synth.max_products)
    parser.add_argument("--max-real-images", type=int, default=0, help="每个 split 的真实图上限（0=全部，冒烟测试用）")
    parser.add_argument("--crop-cache-size", type=int, default=synth.crop_cache_size)
    parser.add_argument("--no-crop-cache", action="store_true", help="关闭单品裁剪缓存")
    parser.add_argument("--force", action="store_true", help="删除已有检测数据后重建")

    # ReID 相关
    parser.add_argument("--val-camera", type=int, default=config.reid.val_camera)

    parser.add_argument("--min-box-size", type=float, default=config.data.min_box_size)
    parser.add_argument("--seed", type=int, default=config.seed)
    return parser.parse_args()


def main() -> None:
    # 先只解析 --config，读取默认值后再完整解析命令行
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", default=None)
    known, _ = bootstrap.parse_known_args()
    config = load_app_config(known.config)
    args = parse_args(config)

    rpc_root = resolve_path(args.rpc_root)
    if not rpc_root.exists():
        raise FileNotFoundError(f"RPC 数据目录不存在：{rpc_root}")

    if args.task in ("detect", "all"):
        options = DetectionOptions(
            num_synthetic=args.num_synthetic,
            products_min=args.products_min,
            products_max=args.products_max,
            image_size=args.image_size,
            jpeg_quality=args.jpeg_quality,
            real_train_ratio=args.real_train_ratio,
            link_mode=args.link_mode,
            max_products=args.max_products,
            max_real_images=args.max_real_images,
            min_box_size=args.min_box_size,
            crop_cache_size=args.crop_cache_size,
            use_crop_cache=not args.no_crop_cache,
            seed=args.seed,
            force=args.force,
        )
        prepare_detection(
            rpc_root=rpc_root,
            out_root=resolve_path(args.detect_out),
            crop_cache_dir=resolve_path(args.crop_cache),
            options=options,
        )

    if args.task in ("reid", "all"):
        prepare_reid(
            rpc_root=rpc_root,
            reid_root=resolve_path(args.reid_out),
            val_camera=args.val_camera,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
