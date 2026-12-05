"""从演示视频导出海报用关键帧（PNG，无损保存）。

默认从 ``assets/demo_dual_cam.mp4`` 导出：
* 第 3 帧（双视角检测 + Global ID + 匹配连线）；
* 第 12 帧（商品被拿走后的场景）；
* 最后一帧（关门结算画面）。

帧号按“人眼看到的第 N 帧”从 1 开始计数；也支持 ``last`` 表示最后一帧。
如需更大画布可加 ``--scale 2``（仅插值放大，不会增加真实细节）。

用法
----
    python tools/export_poster_frames.py
    python tools/export_poster_frames.py --frames 3,12,last --scale 2
    python tools/export_poster_frames.py --video assets/demo_dual_cam.mp4 --out-dir assets/poster_frames
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = PROJECT_ROOT / "assets" / "demo_dual_cam.mp4"
DEFAULT_OUT_DIR = PROJECT_ROOT / "assets" / "poster_frames"


def parse_frame_spec(spec: str, total_frames: int) -> list[tuple[str, int]]:
    """解析 ``3,12,last``，返回 [(原始标记, 0-based 索引)]。"""
    tokens = [token.strip().lower() for token in spec.split(",") if token.strip()]
    if not tokens:
        raise ValueError("--frames 不能为空")
    parsed: list[tuple[str, int]] = []
    for token in tokens:
        if token in ("last", "-1"):
            parsed.append((token, total_frames - 1))
            continue
        number = int(token)
        if not 1 <= number <= total_frames:
            raise ValueError(f"帧号 {number} 超出范围 1..{total_frames}")
        parsed.append((token, number - 1))
    return parsed


def read_frame(capture: cv2.VideoCapture, index: int) -> np.ndarray | None:
    """按索引取帧；个别编码 seek 失败时退回顺序解码。"""
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    if ok and frame is not None:
        return frame

    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame = None
    for _ in range(index + 1):
        ok, frame = capture.read()
        if not ok:
            return None
    return frame


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="导出演示视频关键帧为 PNG")
    parser.add_argument("--video", default=str(DEFAULT_VIDEO), help="演示视频路径")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="PNG 输出目录")
    parser.add_argument("--frames", default="3,12,last", help="帧号列表（1-based，可写 last）")
    parser.add_argument("--scale", type=float, default=1.0, help="可选放大倍数，默认 1.0（原始分辨率）")
    args = parser.parse_args(argv)

    video_path = Path(args.video)
    if not video_path.exists():
        raise SystemExit(f"视频不存在：{video_path}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise SystemExit(f"无法打开视频：{video_path}")
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        capture.release()
        raise SystemExit("无法读取视频总帧数")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[poster] 视频={video_path}，总帧数={total_frames}")

    try:
        for token, index in parse_frame_spec(args.frames, total_frames):
            frame = read_frame(capture, index)
            if frame is None:
                print(f"[poster] 跳过第 {index + 1} 帧：读取失败")
                continue
            if args.scale != 1.0:
                frame = cv2.resize(
                    frame, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_CUBIC
                )
            suffix = "_last" if token in ("last", "-1") else ""
            output = out_dir / f"frame_{index + 1:03d}{suffix}.png"
            cv2.imwrite(str(output), frame)
            size_kb = output.stat().st_size / 1024.0
            print(f"[poster] 第 {index + 1} 帧 -> {output}（{frame.shape[1]}x{frame.shape[0]}，{size_kb:.0f} KB）")
    finally:
        capture.release()

    print(f"[poster] 完成，输出目录：{out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
