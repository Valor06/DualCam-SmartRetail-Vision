from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

if TYPE_CHECKING:  # 仅用于类型检查，避免运行时循环导入
    from core.config import AppConfig, MatchingConfig


@dataclass
class DetectionItem:
    """单路相机单帧目标结构"""
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2) 像素坐标
    cls_id: int
    conf: float
    feat: np.ndarray  # (D,) 已做 L2 归一化的特征向量
    occluded: bool = False
    view_weight: float = 1.0


@dataclass
class MatchedPair:
    """双视角配对结果"""
    cam_a_idx: int
    cam_b_idx: int
    cost: float
    fused_cls_id: int
    fused_conf: float
    fused_feat: np.ndarray
    global_id: Optional[int] = None


@dataclass
class CrossViewMatchOutput:
    """单帧双视角匹配总输出"""
    matched_pairs: List[MatchedPair] = field(default_factory=list)
    unmatched_a: List[int] = field(default_factory=list)
    unmatched_b: List[int] = field(default_factory=list)


def compute_iou(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area
    return inter_area / union_area if union_area > 0.0 else 0.0


def l2_normalize(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < eps:
        return vec.astype(np.float32)
    return (vec / norm).astype(np.float32)


class CrossViewMatcher:
    """
    双摄像头跨视角目标关联器：
    外观特征余弦距离 + 类别约束 + 货架层板空间先验 + 手部遮挡降权 + 匈牙利匹配
    """

    def __init__(
        self,
        w_feat: float = 0.65,
        w_cls: float = 0.20,
        w_spatial: float = 0.15,
        max_match_cost: float = 0.55,
        occ_iou_thresh: float = 0.25,
        occ_weight_factor: float = 0.35,
        row_bands: Optional[List[Tuple[float, float]]] = None,
    ) -> None:
        """
        Args:
            w_feat: 外观特征余弦距离权重
            w_cls: 类别不一致惩罚权重
            w_spatial: 货架层板空间先验权重（归一化 y 中心点落在不同层带的惩罚）
            max_match_cost: 超过该代价视为无效匹配
            occ_iou_thresh: 商品框与手部框 IoU 超过此值视为被遮挡
            occ_weight_factor: 被遮挡视角特征融合权重缩放系数
            row_bands: 归一化高度 [0, 1] 的层板区间列表，例如 [(0.0, 0.35), (0.35, 0.7), (0.7, 1.0)]
        """
        self.w_feat = w_feat
        self.w_cls = w_cls
        self.w_spatial = w_spatial
        self.max_match_cost = max_match_cost
        self.occ_iou_thresh = occ_iou_thresh
        self.occ_weight_factor = occ_weight_factor
        self.row_bands = row_bands or []
        self._next_global_id = 1

    @classmethod
    def from_config(cls, config: "AppConfig | MatchingConfig | None" = None) -> "CrossViewMatcher":
        """从项目配置构造匹配器（传入 ``AppConfig`` 或 ``MatchingConfig`` 均可）。"""
        from core.config import AppConfig, MatchingConfig, load_app_config

        if config is None:
            config = load_app_config()
        matching: MatchingConfig = config.matching if isinstance(config, AppConfig) else config
        return cls(
            w_feat=matching.w_feat,
            w_cls=matching.w_cls,
            w_spatial=matching.w_spatial,
            max_match_cost=matching.max_match_cost,
            occ_iou_thresh=matching.occ_iou_thresh,
            occ_weight_factor=matching.occ_weight_factor,
            row_bands=[tuple(band) for band in matching.row_bands],
        )

    def _get_row_band(self, bbox: Tuple[float, float, float, float], img_h: float) -> int:
        if not self.row_bands or img_h <= 0:
            return -1
        cy = 0.5 * (bbox[1] + bbox[3]) / img_h
        for idx, (y_min, y_max) in enumerate(self.row_bands):
            if y_min <= cy < y_max:
                return idx
        return len(self.row_bands) - 1

    def mark_occlusion(
        self,
        items: List[DetectionItem],
        hand_boxes: Optional[List[Tuple[float, float, float, float]]] = None,
    ) -> List[DetectionItem]:
        if not hand_boxes:
            for item in items:
                item.occluded = False
                item.view_weight = 1.0
            return items

        for item in items:
            max_iou = max(compute_iou(item.bbox, hb) for hb in hand_boxes)
            if max_iou >= self.occ_iou_thresh:
                item.occluded = True
                item.view_weight = self.occ_weight_factor
            else:
                item.occluded = False
                item.view_weight = 1.0
        return items

    def _build_cost_matrix(
        self,
        items_a: List[DetectionItem],
        items_b: List[DetectionItem],
        img_size_a: Tuple[int, int],
        img_size_b: Tuple[int, int],
    ) -> np.ndarray:
        n_a, n_b = len(items_a), len(items_b)
        cost = np.zeros((n_a, n_b), dtype=np.float32)

        feats_a = np.stack([l2_normalize(x.feat) for x in items_a], axis=0)  # (N_a, D)
        feats_b = np.stack([l2_normalize(x.feat) for x in items_b], axis=0)  # (N_b, D)
        sim_matrix = np.clip(feats_a @ feats_b.T, -1.0, 1.0)
        feat_cost = 0.5 * (1.0 - sim_matrix)  # 映射到 [0, 1]，0 表示完全一致

        bands_a = [self._get_row_band(x.bbox, float(img_size_a[1])) for x in items_a]
        bands_b = [self._get_row_band(x.bbox, float(img_size_b[1])) for x in items_b]

        for i, a in enumerate(items_a):
            for j, b in enumerate(items_b):
                cls_cost = 0.0 if a.cls_id == b.cls_id else 1.0
                if bands_a[i] == -1 or bands_b[j] == -1:
                    spatial_cost = 0.0
                else:
                    spatial_cost = 0.0 if bands_a[i] == bands_b[j] else 1.0

                # 若任一方被严重遮挡，略微降低空间层带硬约束权重，更依赖外观与类别
                occ_scale = 0.5 if (a.occluded or b.occluded) else 1.0
                cost[i, j] = (
                    self.w_feat * float(feat_cost[i, j])
                    + self.w_cls * cls_cost
                    + self.w_spatial * occ_scale * spatial_cost
                )

        return cost

    def _fuse_pair(self, a: DetectionItem, b: DetectionItem) -> Tuple[int, float, np.ndarray]:
        """遮挡感知特征与类别融合：优先信任未被遮挡视角"""
        wa = a.view_weight * max(a.conf, 1e-3)
        wb = b.view_weight * max(b.conf, 1e-3)
        total_w = max(wa + wb, 1e-8)

        fused_feat = l2_normalize((wa * l2_normalize(a.feat) + wb * l2_normalize(b.feat)) / total_w)

        if a.occluded and not b.occluded:
            fused_cls = b.cls_id
        elif b.occluded and not a.occluded:
            fused_cls = a.cls_id
        else:
            fused_cls = a.cls_id if wa >= wb else b.cls_id

        fused_conf = float(np.clip((wa * a.conf + wb * b.conf) / total_w, 0.0, 1.0))
        return fused_cls, fused_conf, fused_feat

    def match(
        self,
        items_a: List[DetectionItem],
        items_b: List[DetectionItem],
        hand_boxes_a: Optional[List[Tuple[float, float, float, float]]] = None,
        hand_boxes_b: Optional[List[Tuple[float, float, float, float]]] = None,
        img_size_a: Tuple[int, int] = (1280, 720),
        img_size_b: Tuple[int, int] = (1280, 720),
        assign_global_ids: bool = True,
    ) -> CrossViewMatchOutput:
        items_a = self.mark_occlusion(items_a, hand_boxes_a)
        items_b = self.mark_occlusion(items_b, hand_boxes_b)

        if not items_a or not items_b:
            return CrossViewMatchOutput(
                matched_pairs=[],
                unmatched_a=list(range(len(items_a))),
                unmatched_b=list(range(len(items_b))),
            )

        cost_matrix = self._build_cost_matrix(items_a, items_b, img_size_a, img_size_b)
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        matched_pairs: List[MatchedPair] = []
        used_a = set()
        used_b = set()

        for r, c in zip(row_ind, col_ind):
            pair_cost = float(cost_matrix[r, c])
            if pair_cost <= self.max_match_cost:
                fused_cls, fused_conf, fused_feat = self._fuse_pair(items_a[r], items_b[c])
                gid = None
                if assign_global_ids:
                    gid = self._next_global_id
                    self._next_global_id += 1
                matched_pairs.append(
                    MatchedPair(
                        cam_a_idx=int(r),
                        cam_b_idx=int(c),
                        cost=pair_cost,
                        fused_cls_id=fused_cls,
                        fused_conf=fused_conf,
                        fused_feat=fused_feat,
                        global_id=gid,
                    )
                )
                used_a.add(int(r))
                used_b.add(int(c))

        unmatched_a = [i for i in range(len(items_a)) if i not in used_a]
        unmatched_b = [j for j in range(len(items_b)) if j not in used_b]

        return CrossViewMatchOutput(
            matched_pairs=matched_pairs,
            unmatched_a=unmatched_a,
            unmatched_b=unmatched_b,
        )