"""一键双摄可视化演示：等价于 ``python main.py``，结果保存到 ``assets/``。

演示内容
--------
默认从 RPC val2019 选一张真实货架图，自动构造双视角序列：
* 右视角为镜像 + 亮度/平移扰动，模拟第二台相机；
* 第 9 帧左右两路同时“拿走”两个商品，第 29 帧放回其中一个；
* 逐帧执行 检测 -> ReID -> 跨视角匈牙利匹配 -> Global ID 跟踪 -> 交易状态机；
* 输出 ``assets/demo_dual_cam.mp4`` 与 ``assets/demo_dual_cam.gif``。

用法
----
    python tools/demo_dual_cam.py
    python tools/demo_dual_cam.py --frames 90 --max-side 1080
    python tools/demo_dual_cam.py --left 0 --right 1 --limit 300
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> int:
    from main import main as run_demo

    return run_demo(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
