from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Dict, List, Optional

if TYPE_CHECKING:  # 仅用于类型检查，避免运行时循环导入
    from core.config import AppConfig, TransactionConfig


class DoorState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"


class ItemTradeState(str, Enum):
    IN_SHELF = "IN_SHELF"
    SUSPECT_TAKEN = "SUSPECT_TAKEN"
    TAKEN_OUT = "TAKEN_OUT"
    PUT_BACK = "PUT_BACK"


@dataclass
class TrackedItemRecord:
    global_id: int
    cls_id: int
    state: ItemTradeState = ItemTradeState.IN_SHELF
    present_in_init: bool = True
    missing_frames: int = 0
    reappear_frames: int = 0
    touched_by_hand: bool = False
    last_seen_frame: int = 0


@dataclass
class TransactionSummary:
    """关门结算输出"""
    purchased_items: List[Dict[str, int]] = field(default_factory=list)  # [{"cls_id": 3, "count": 1}]
    put_back_count: int = 0
    touched_only_count: int = 0
    has_discrepancy: bool = False
    events: List[Dict[str, object]] = field(default_factory=list)


class TransactionFSM:
    """
    无人零售柜商品拿取 / 放回交易状态机
    """

    def __init__(
        self,
        missing_frames_thresh: int = 12,
        reappear_frames_thresh: int = 6,
    ) -> None:
        """
        Args:
            missing_frames_thresh: 连续未见多少帧后确认商品被拿走（防手部短时遮挡误判）
            reappear_frames_thresh: 曾被拿走的物品再次稳定出现多少帧后确认放回
        """
        self.missing_frames_thresh = missing_frames_thresh
        self.reappear_frames_thresh = reappear_frames_thresh

        self.door_state: DoorState = DoorState.CLOSED
        self.frame_idx: int = 0
        self.records: Dict[int, TrackedItemRecord] = {}
        self.initial_inventory: Dict[int, int] = {}  # cls_id -> count
        self.events: List[Dict[str, object]] = []

    @classmethod
    def from_config(cls, config: "AppConfig | TransactionConfig | None" = None) -> "TransactionFSM":
        """从项目配置构造状态机（传入 ``AppConfig`` 或 ``TransactionConfig`` 均可）。"""
        from core.config import AppConfig, TransactionConfig, load_app_config

        if config is None:
            config = load_app_config()
        transaction: TransactionConfig = (
            config.transaction if isinstance(config, AppConfig) else config
        )
        return cls(
            missing_frames_thresh=transaction.missing_frames_thresh,
            reappear_frames_thresh=transaction.reappear_frames_thresh,
        )

    def _count_by_cls(self, states: Optional[set[ItemTradeState]] = None) -> Dict[int, int]:
        if states is None:
            states = {ItemTradeState.IN_SHELF, ItemTradeState.SUSPECT_TAKEN, ItemTradeState.PUT_BACK}
        counts: Dict[int, int] = {}
        for rec in self.records.values():
            if rec.state in states:
                counts[rec.cls_id] = counts.get(rec.cls_id, 0) + 1
        return counts

    def open_door(self, visible_items: List[TupleIdCls]) -> None:
        """
        开门初始化本轮交易会话。
        visible_items: [(global_id, cls_id), ...]
        """
        self.door_state = DoorState.OPEN
        self.frame_idx = 0
        self.records.clear()
        self.events.clear()

        init_counts: Dict[int, int] = {}
        for gid, cls_id in visible_items:
            self.records[gid] = TrackedItemRecord(
                global_id=gid,
                cls_id=cls_id,
                state=ItemTradeState.IN_SHELF,
                present_in_init=True,
                last_seen_frame=0,
            )
            init_counts[cls_id] = init_counts.get(cls_id, 0) + 1

        self.initial_inventory = init_counts
        self.events.append({
            "type": "DOOR_OPEN",
            "frame": 0,
            "initial_inventory": dict(self.initial_inventory),
        })

    def step(
        self,
        visible_items: List[TupleIdCls],
        hand_near_gids: Optional[set[int]] = None,
    ) -> None:
        """
        逐帧更新状态机。
        visible_items: 当前帧双视角融合后可见的 [(global_id, cls_id), ...]
        hand_near_gids: 当前帧与手部发生交互/遮挡的 global_id 集合
        """
        if self.door_state != DoorState.OPEN:
            return

        self.frame_idx += 1
        hand_near = hand_near_gids or set()
        visible_map: Dict[int, int] = {gid: cls_id for gid, cls_id in visible_items}

        # 1. 标记本帧手部触碰
        for gid in hand_near:
            if gid in self.records:
                self.records[gid].touched_by_hand = True

        # 2. 处理当前帧可见目标
        for gid, cls_id in visible_map.items():
            if gid not in self.records:
                # 开门后才出现的新目标（极少数情况）
                self.records[gid] = TrackedItemRecord(
                    global_id=gid,
                    cls_id=cls_id,
                    state=ItemTradeState.IN_SHELF,
                    present_in_init=False,
                    last_seen_frame=self.frame_idx,
                )
                continue

            rec = self.records[gid]
            rec.last_seen_frame = self.frame_idx

            if rec.state == ItemTradeState.SUSPECT_TAKEN:
                # 短暂消失后又出现，视为未拿走或放回原位
                rec.state = ItemTradeState.IN_SHELF
                rec.missing_frames = 0
                rec.reappear_frames = 0
            elif rec.state == ItemTradeState.TAKEN_OUT:
                rec.reappear_frames += 1
                if rec.reappear_frames >= self.reappear_frames_thresh:
                    rec.state = ItemTradeState.PUT_BACK
                    rec.missing_frames = 0
                    self.events.append({
                        "type": "PUT_BACK",
                        "frame": self.frame_idx,
                        "global_id": gid,
                        "cls_id": rec.cls_id,
                    })
            elif rec.state == ItemTradeState.PUT_BACK:
                rec.missing_frames = 0

        # 3. 处理当前帧未见目标
        for gid, rec in self.records.items():
            if gid in visible_map:
                continue

            if rec.state in {ItemTradeState.IN_SHELF, ItemTradeState.PUT_BACK}:
                rec.missing_frames += 1
                rec.state = ItemTradeState.SUSPECT_TAKEN
            elif rec.state == ItemTradeState.SUSPECT_TAKEN:
                rec.missing_frames += 1
                # 若有手部交互，加快确认拿取；否则按标准帧数阈值判定
                effective_thresh = (
                    max(3, self.missing_frames_thresh // 2)
                    if rec.touched_by_hand
                    else self.missing_frames_thresh
                )
                if rec.missing_frames >= effective_thresh:
                    rec.state = ItemTradeState.TAKEN_OUT
                    self.events.append({
                        "type": "TAKEN_OUT",
                        "frame": self.frame_idx,
                        "global_id": gid,
                        "cls_id": rec.cls_id,
                    })

    def close_door(self) -> TransactionSummary:
        """关门结算，结合事件流与前后库存差分输出最终交易结果"""
        self.door_state = DoorState.CLOSED

        # 关门瞬间仍处于 SUSPECT_TAKEN 且接近阈值的，视作拿走
        for gid, rec in self.records.items():
            if rec.state == ItemTradeState.SUSPECT_TAKEN and rec.missing_frames >= max(
                2, self.missing_frames_thresh // 2
            ):
                rec.state = ItemTradeState.TAKEN_OUT
                self.events.append({
                    "type": "TAKEN_OUT_AT_CLOSE",
                    "frame": self.frame_idx,
                    "global_id": gid,
                    "cls_id": rec.cls_id,
                })

        taken_by_cls: Dict[int, int] = {}
        put_back_count = 0
        touched_only_count = 0

        for rec in self.records.values():
            if rec.state == ItemTradeState.TAKEN_OUT:
                taken_by_cls[rec.cls_id] = taken_by_cls.get(rec.cls_id, 0) + 1
            elif rec.state == ItemTradeState.PUT_BACK:
                put_back_count += 1
            elif rec.touched_by_hand and rec.state == ItemTradeState.IN_SHELF:
                touched_only_count += 1

        end_inventory = self._count_by_cls()
        diff_by_cls: Dict[int, int] = {}
        all_cls = set(self.initial_inventory.keys()) | set(end_inventory.keys())
        for c in all_cls:
            delta = self.initial_inventory.get(c, 0) - end_inventory.get(c, 0)
            if delta > 0:
                diff_by_cls[c] = delta

        # 交叉校验事件统计与库存差分是否一致
        has_discrepancy = (taken_by_cls != diff_by_cls)

        purchased_items = [
            {"cls_id": c, "count": cnt}
            for c, cnt in sorted(taken_by_cls.items())
            if cnt > 0
        ]

        summary = TransactionSummary(
            purchased_items=purchased_items,
            put_back_count=put_back_count,
            touched_only_count=touched_only_count,
            has_discrepancy=has_discrepancy,
            events=list(self.events),
        )
        return summary


TupleIdCls = tuple[int, int]