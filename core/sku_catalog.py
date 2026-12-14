"""SKU 类别名称、中文品类标签、模拟单价与电子小票生成模块。

优先从权重自带的类别表（YOLO ``model.names`` / ReID ``meta["classes"]`` / ``class_map.json``）
读取真实 SKU 名称；并根据 RPC 2019 商品大类映射直观的中文标签与确定性模拟单价，
用于交互式可视化购物台与关门电子小票结算。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Mapping, Sequence

from core.transaction_fsm import TransactionSummary

# RPC 2019 常见 17 个超类关键字 -> (中文品类, 价格区间 [min, max])
_CATEGORY_RULES: list[tuple[str, str, tuple[float, float]]] = [
    ("puffed_food", "膨化食品", (4.5, 9.5)),
    ("dried_fruit", "坚果干果", (8.0, 18.0)),
    ("dried_food", "干货零食", (6.0, 14.0)),
    ("instant_drink", "冲调饮品", (5.5, 15.0)),
    ("instant_noodles", "方便面食", (4.5, 8.5)),
    ("dessert", "糕点甜品", (5.0, 12.0)),
    ("drink", "瓶装饮料", (3.0, 7.5)),
    ("alcohol", "酒水饮品", (8.0, 26.0)),
    ("milk", "乳制品", (4.0, 11.0)),
    ("canned_food", "罐头食品", (7.5, 16.0)),
    ("chocolate", "巧克力", (6.5, 19.0)),
    ("gum", "口香糖", (3.5, 9.0)),
    ("candy", "糖果", (3.5, 10.0)),
    ("seasoner", "调味品", (5.0, 15.0)),
    ("personal_hygiene", "个人护理", (9.0, 25.0)),
    ("tissue", "生活用纸", (3.0, 12.0)),
    ("stationery", "文具用品", (2.5, 12.0)),
]


@dataclass(frozen=True)
class SKUInfo:
    """单个 SKU 的展示与计价信息。"""

    cls_id: int
    sku_name: str
    category_cn: str
    display_name: str
    unit_price: float


@dataclass
class ReceiptItem:
    """电子小票中的单条明细。"""

    cls_id: int
    sku_name: str
    display_name: str
    category_cn: str
    unit_price: float
    count: int
    subtotal: float


@dataclass
class Receipt:
    """关门自动生成的结构化电子小票。"""

    order_id: str
    timestamp: str
    items: list[ReceiptItem] = field(default_factory=list)
    total_count: int = 0
    total_amount: float = 0.0
    put_back_count: int = 0
    touched_only_count: int = 0
    has_discrepancy: bool = False
    events: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    def to_csv(self) -> str:
        lines = ["cls_id,sku_name,display_name,category_cn,unit_price,count,subtotal"]
        for item in self.items:
            lines.append(
                f"{item.cls_id},{item.sku_name},{item.display_name},"
                f"{item.category_cn},{item.unit_price:.2f},{item.count},{item.subtotal:.2f}"
            )
        lines.append(f",,,,TOTAL,{self.total_count},{self.total_amount:.2f}")
        return "\n".join(lines) + "\n"


def _deterministic_price(cls_id: int, sku_name: str, low: float, high: float) -> float:
    """根据 SKU 生成稳定的 0.5 元步长单价，保证同一商品每次运行价格一致。"""
    digest = hashlib.md5(f"{cls_id}:{sku_name}".encode("utf-8")).hexdigest()
    ratio = int(digest[:8], 16) / 0xFFFFFFFF
    raw = low + ratio * (high - low)
    return round(raw * 2.0) / 2.0


def _infer_category_and_price(cls_id: int, sku_name: str) -> tuple[str, float]:
    lowered = sku_name.lower()
    for keyword, cn_name, (low, high) in _CATEGORY_RULES:
        if keyword in lowered:
            return cn_name, _deterministic_price(cls_id, sku_name, low, high)
    return "零售商品", _deterministic_price(cls_id, sku_name, 3.5, 16.0)


class SKUCatalog:
    """管理全部 SKU 名称与单价，并负责将交易汇总转为电子小票。"""

    def __init__(self, class_names: Sequence[str] | Mapping[int, str] | None = None) -> None:
        self._names: dict[int, str] = {}
        if isinstance(class_names, Mapping):
            for k, v in class_names.items():
                self._names[int(k)] = str(v)
        elif class_names is not None:
            for idx, name in enumerate(class_names):
                self._names[idx] = str(name)
        self._cache: dict[int, SKUInfo] = {}

    @classmethod
    def from_models(cls, detector: Any = None, extractor: Any = None) -> "SKUCatalog":
        """优先从 detector / extractor 已加载的权重元数据中提取类别名。"""
        names: dict[int, str] = {}

        if detector is not None:
            if getattr(detector, "class_names", None):
                for i, n in enumerate(detector.class_names):
                    names[i] = str(n)
            model = getattr(detector, "_model", None)
            model_names = getattr(model, "names", None) if model is not None else None
            if isinstance(model_names, Mapping):
                for k, v in model_names.items():
                    names.setdefault(int(k), str(v))
            elif isinstance(model_names, (list, tuple)):
                for i, v in enumerate(model_names):
                    names.setdefault(i, str(v))

        if extractor is not None and getattr(extractor, "class_names", None):
            for i, n in enumerate(extractor.class_names):
                if i not in names or names[i].startswith("class_"):
                    names[i] = str(n)

        return cls(names)

    def get(self, cls_id: int) -> SKUInfo:
        cid = int(cls_id)
        if cid in self._cache:
            return self._cache[cid]
        sku_name = self._names.get(cid, f"SKU_{cid:03d}")
        category_cn, price = _infer_category_and_price(cid, sku_name)
        if sku_name.startswith("SKU_") or sku_name.startswith("class_"):
            display_name = f"{category_cn} #{cid}"
        else:
            display_name = f"{category_cn} ({sku_name})"
        info = SKUInfo(
            cls_id=cid,
            sku_name=sku_name,
            category_cn=category_cn,
            display_name=display_name,
            unit_price=price,
        )
        self._cache[cid] = info
        return info

    def build_receipt(self, summary: TransactionSummary) -> Receipt:
        now = datetime.now()
        order_id = f"SR-{now.strftime('%Y%m%d-%H%M%S')}"
        items: list[ReceiptItem] = []
        total_count = 0
        total_amount = 0.0

        for entry in summary.purchased_items:
            cid = int(entry["cls_id"])
            count = int(entry["count"])
            if count <= 0:
                continue
            info = self.get(cid)
            subtotal = round(info.unit_price * count, 2)
            items.append(
                ReceiptItem(
                    cls_id=cid,
                    sku_name=info.sku_name,
                    display_name=info.display_name,
                    category_cn=info.category_cn,
                    unit_price=info.unit_price,
                    count=count,
                    subtotal=subtotal,
                )
            )
            total_count += count
            total_amount = round(total_amount + subtotal, 2)

        return Receipt(
            order_id=order_id,
            timestamp=now.strftime("%Y-%m-%d %H:%M:%S"),
            items=items,
            total_count=total_count,
            total_amount=total_amount,
            put_back_count=int(summary.put_back_count),
            touched_only_count=int(summary.touched_only_count),
            has_discrepancy=bool(summary.has_discrepancy),
            events=list(summary.events),
        )
