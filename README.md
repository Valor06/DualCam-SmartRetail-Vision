# DualCam-SmartRetail-Vision

> 基于双摄像头多视角视觉融合的智能零售柜识别与结算系统。

项目以 RPC（Retail Product Checkout）2019 为数据基础，串联 **YOLOv8n 商品检测 → ResNet-18 ReID 特征 → 跨视角匈牙利匹配去重 → 交易状态机 → 库存差分结算**，用于研究双摄场景下的重复计数、遮挡漏检和拿取/放回判定问题。当前定位为**研究/演示原型**，不是生产级结算系统。

![双摄演示](assets/demo_dual_cam.gif)

## 效果演示

演示视频：[assets/demo_dual_cam.mp4](assets/demo_dual_cam.mp4)

| 开门盘点：双视角检测 + Global ID | 取放追踪：商品离开货架 | 关门结算：自动生成清单 |
| :---: | :---: | :---: |
| ![开门盘点](assets/poster_frames/frame_003.jpg) | ![取放追踪](assets/poster_frames/frame_012.jpg) | ![关门结算](assets/poster_frames/frame_096_last.jpg) |

> 上面的动图与关键帧来自 `tools/demo_dual_cam.py` 的合成双视角演示：右视角由左视角镜像 + 亮度/平移扰动生成，并自动模拟“拿走两个商品、放回其中一个”的事件。高清 PNG 原图保留在 `assets/poster_frames/`。

## 系统架构与核心特性

![系统架构](assets/poster_charts/fig0_system_architecture.png)

- **双路采集解耦**：摄像头、视频、图片序列统一抽象为帧迭代器，左右视角分别执行检测与 ReID，输入源可独立替换。
- **YOLOv8n 检测 + 滑动窗口/帧迟滞防抖**：每路独立推理输出 `bbox / cls_id / confidence`；跨帧关联使用特征 EMA 与连续帧迟滞，抑制单帧漏检和误检。
- **跨视角去重**：ResNet-18 输出 512 维 L2 归一化特征，结合类别约束、货架层板空间先验、手部遮挡降权和匈牙利算法做一一匹配，同一物理商品只计一次。
- **交易状态机结算**：`IN_SHELF → SUSPECT_TAKEN → TAKEN_OUT / PUT_BACK`，开门建立会话、关门结算；事件流统计与开/关门库存差分交叉校验，输出购买清单、放回数量和差异标记。

## 项目目录结构

```text
DualCam-SmartRetail-Vision/
├── app.py                          # Streamlit 交互式可视化与自选商品结算平台
├── main.py                         # 双路联调与可视化主入口
├── configs/
│   └── retail_config.yaml          # 路径、检测、ReID、匹配、状态机统一配置
├── core/
│   ├── config.py                   # 类型化配置 + 自动设备检测
│   ├── cross_view_matcher.py       # 跨视角匈牙利匹配
│   ├── interactive_session.py      # 交互式双视角货架会话与剧本推演引擎
│   ├── sku_catalog.py              # RPC SKU 名称映射、计价与电子小票生成
│   └── transaction_fsm.py          # 交易状态机
├── models/
│   ├── detector.py                 # YOLOv8 推理封装
│   └── reid_extractor.py           # ResNet-18 512 维特征提取
├── tools/
│   ├── prepare_data.py             # 检测拼贴合成 + ReID 多视角清单
│   ├── train_yolo.py               # YOLOv8-nano 训练
│   ├── train_reid.py               # ResNet-18 ReID 训练
│   ├── eval_ablation.py            # 双视角消融实验
│   ├── demo_dual_cam.py            # 一键演示脚本
│   ├── plot_architecture.py        # 系统架构图
│   ├── plot_poster_charts.py       # 训练/数据/消融图表
│   ├── export_poster_frames.py     # 从演示视频导出关键帧
│   ├── rpc_inspect.py              # RPC 标注结构速查
│   ├── stream_unzip.py             # 流式解压辅助
│   └── prepare_rpc_yolo.py         # 旧版单图转换脚本（仅作对照）
├── assets/
│   ├── demo_dual_cam.gif           # 演示动图
│   ├── demo_dual_cam.mp4           # 演示视频
│   ├── poster_frames/              # 三张关键帧（JPG + 高清 PNG）
│   └── poster_charts/              # 架构图与实验图表
├── datasets/                       # 数据集（.gitignore，不随仓库分发）
├── outputs/                        # 权重与训练产物（.gitignore）
├── requirements.txt
├── LICENSE
└── README.md
```

## 快速开始

### 1. 安装依赖

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

如需 GPU 版 PyTorch，请按 [pytorch.org](https://pytorch.org/) 的 CUDA 版本命令先安装 `torch/torchvision`，再安装其余依赖。ONNX 推理后端为可选项，需要额外安装 `onnxruntime`。

### 2. 准备数据与权重

仓库**不包含** RPC 数据集与训练权重。如果只想运行推理/演示，可直接从 GitHub Release 下载已训练权重：

- **Release 页面（tag `1.0`）**：https://github.com/Valor06/DualCam-SmartRetail-Vision/releases/tag/1.0
- **全部 Releases**：https://github.com/Valor06/DualCam-SmartRetail-Vision/releases

下载后放到以下默认路径：

| 权重 | 放置路径 |
| --- | --- |
| YOLOv8n 检测权重 | `outputs/detector/rpc_yolov8n_best.pt` |
| ResNet-18 ReID 权重 | `outputs/reid/resnet18_rpc.pth` |

> Release 资产文件名可能带版本号，下载后按上表重命名即可；如果 Release 提供了权重压缩包，可直接解压到项目根目录。权重文件不进入 Git 仓库，仅通过 Release 分发。

需要从头训练时，再执行下面的数据准备与训练命令：

```bash
python tools/prepare_data.py --task all
python tools/train_yolo.py
python tools/train_reid.py
```

训练完成后默认权重路径：

- 检测：`outputs/detector/rpc_yolov8n_best.pt`
- ReID：`outputs/reid/resnet18_rpc.pth`

### 3. 运行交互式可视化平台（Streamlit Web UI，推荐）

在原有双视角视觉管线基础上，本项目新增了交互式 Web 可视化平台（`app.py`），支持上传任意货架图或使用内置示例图，**自主选择任意商品执行“拿走 / 放回”**，实时驱动 YOLOv8 + ReID + 跨视角匈牙利匹配 + 交易状态机，并生成可导出的电子小票与自定义演示 GIF：

```bash
streamlit run app.py
```

启动后在浏览器访问 `http://localhost:8501`，核心功能包括：
- **交互式自选商品购物台**：货架商品卡片展示（缩略图、Global ID、品类与单价、双视角状态），一键或批量拿走/放回，实时展示双视角匹配连线、购物车与状态机事件流，支持关门生成电子小票（导出 JSON / CSV）。
- **自定义剧本推演与帧级回放**：自由组合多件“拿走商品”与“中途放回商品”，逐帧拖动查看状态迁移并一键导出自定义 GIF。
- **双视角视频流检测 & 算法实时调参**：支持在线调节 `conf`、`IoU`、`max_match_cost`、防抖帧数，并集成系统架构与消融实验看板。

| 初始开门盘点与跨视角匹配连线 | 自主选择商品拿取与实时状态机日志 | 关门自动生成电子小票 |
| :---: | :---: | :---: |
| ![初始盘点](assets/webui_screenshots/webui_01_init_dualcam.png) | ![自选拿取](assets/webui_screenshots/webui_02_select_and_cart.png) | ![关门小票](assets/webui_screenshots/webui_03_settlement_receipt.png) |

### 4. 运行命令行演示

```bash
# 一键合成双视角演示（结果写入 assets/）
python tools/demo_dual_cam.py

# 等价入口
python main.py

# 两个摄像头
python main.py --left 0 --right 1 --limit 300

# 单摄像头联调（同一设备打开两路）
python main.py --left 0 --right 0 --limit 300

# 两段视频 / 两个图片目录
python main.py --left left.mp4 --right right.mp4
python main.py --left datasets/left_imgs --right datasets/right_imgs

# 摄像头排查
python main.py --list-cameras
python main.py --left 0 --right 1 --camera-backend dshow
```

常用参数：`--frames`（合成序列长度）、`--max-side`（输入缩放）、`--conf`（检测阈值）、`--limit`（真实视频/摄像头帧数上限）、`--no-video/--no-gif`（关闭输出）、`--show`（实时预览）。

> 演示默认从 RPC val2019 自动选择真实货架图并模拟双视角；真实场景没有 RPC 商品时，检测结果可能为空或误检，这属于训练域与应用域的差异。

## 实验结果

检测模型（YOLOv8n，50 epochs，自建 train/val 划分）：mAP@0.5 ≈ **0.853**，mAP@0.5:0.95 ≈ **0.696**。

ReID（ResNet-18，512 维，留出 camera3 视角）：同底库 Rank-1 = **1.000**。该指标偏乐观，仅用于验证训练流程。

双视角消融（60 组留出真实场景，检测阈值 0.4，按类别计数精确匹配率）：

| 策略 | 正常场景 | 手部遮挡场景 |
| --- | ---: | ---: |
| 仅顶部视角 | 58.5% | 41.5% |
| 仅底部视角 | 59.5% | 43.0% |
| 双视角直接相加（无去重） | 7.9% | 17.7% |
| 本系统（ReID + 空间先验 + 匈牙利 + 遮挡降权） | **60.8%** | **53.1%** |

复现命令：

```bash
python tools/eval_ablation.py --num-samples 60 --conf 0.4
python tools/plot_poster_charts.py
```

![训练曲线](assets/poster_charts/fig1_training_curves.png)

![数据集构成](assets/poster_charts/fig2_dataset_dist.png)

![消融对比](assets/poster_charts/fig3_ablation_comparison.png)

## 权重与数据集说明

- **数据集**：RPC 2019 由 Megvii Research Nanjing 发布，仅限非商业研究使用（CC BY-NC-SA 2.0）。请从官方渠道下载，并按以下结构放置：
  ```text
  datasets/RPC_raw/
  ├── train2019/
  ├── val2019/
  ├── test2019/
  ├── instances_train2019.json
  ├── instances_val2019.json
  └── instances_test2019.json
  ```
- **预训练权重**：`configs/retail_config.yaml` 中 `paths.pretrained_weights` 默认指向 `../archive/yolov8n.pt`。如果本地没有该文件，可下载官方 `yolov8n.pt` 放到该路径，或修改配置。
- **微调权重**：`*.pt` / `*.pth` 已被 `.gitignore` 排除。可直接从 [Release 1.0](https://github.com/Valor06/DualCam-SmartRetail-Vision/releases/tag/1.0) 下载，或训练生成后放到：
  - `outputs/detector/rpc_yolov8n_best.pt`
  - `outputs/reid/resnet18_rpc.pth`
- `datasets/` 与 `outputs/` 均不进入 Git 仓库，避免提交数十 GB 数据和权重。

## 已知局限

1. **硬件与实时性**：完整演示在 CPU 上需要数分钟；实时部署建议使用 GPU，并适当降低输入分辨率或跳帧。
2. **光照与遮挡**：强反光、暗光、密集遮挡和手部交互仍会影响检测与计数；状态机阈值需要按实际帧率和场景标定。
3. **域差异**：检测训练集以“单品抠图拼贴 + 部分真实 val2019”为主，与真实货架的复杂背景仍有差距；上线前建议采集目标场景数据做微调。
4. **ReID 指标偏乐观**：Rank-1 在同底库上计算，且 RPC 同 SKU 多视角差异较小；真实开放场景需要跨摄像头、跨时间评估。
5. **双摄演示为模拟**：演示中的右视角由镜像 + 亮度/平移扰动生成，不是标定过的双目系统，不包含真实视差、相机内外参和同步硬件。
6. **单帧可见性假设**：交易状态机主要依赖商品在画面中的持续可见性，默认没有接入手部检测/开门传感器；遮挡严重时需要更鲁棒的跟踪与先验。
7. **细粒度类别不平衡**：200 个 SKU 中部分类别样本较少，仍可能混淆；可结合条码/价签 OCR 进一步约束。
8. **仅支持双路**：当前实现围绕左右两路设计，扩展到多相机需要额外的全局关联和标定。

## 许可

本项目代码采用 [MIT License](LICENSE)（Copyright © 2026 valor0311 / Ding Shuai）。

RPC 数据集版权归原作者所有，遵循 CC BY-NC-SA 2.0，仅限非商业研究使用；数据集与训练权重不随本仓库分发。

## 致谢

感谢 RPC 2019 数据集作者与 Ultralytics YOLOv8、PyTorch、OpenCV、SciPy 等开源项目。
