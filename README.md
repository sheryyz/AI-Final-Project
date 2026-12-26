# KITTI 道路场景车辆检测与多目标跟踪

给定一段行车视频，先逐帧找出车辆，再为跨帧出现的同一辆车分配持续的编号。项目对应《人工智能原理与技术》第 1 题。采用 [TWiX 原论文](https://www.sciencedirect.com/science/article/pii/S0031320324009208) 的 C-TWiX 方法，复现 KITTI Car 验证集上的推理和评测，另接入 YOLOX-S 从原图检测。均使用公开预训练权重，Windows x64 CPU 可运行。

[演示视频](outputs/demo/0002_tiled.mp4) · [指标总表](outputs/results/permatrack_val/summary.csv) · [逐序列结果](outputs/results/permatrack_val/sequences.csv) · [算法与评测口径](knowledge/METHOD.md) · [项目进度](knowledge/STATE.md)

![KITTI 0002 分块检测跟踪预览，彩线表示最近观测的轨迹](outputs/demo/0002_tiled.jpg)

## 从哪里开始

在项目根目录打开 PowerShell。新机器先安装一次项目环境。

```powershell
.\scripts\setup.ps1
.\run.ps1 -Mode tracking
.\run.ps1 -Mode test
.\run.ps1 -Mode demo
```

| 命令选项 | 作用 |
| --- | --- |
| `tracking` | 准备作者权重、PermaTrack 框和标注，跑完整 9 段验证集、5 种跟踪配置及身份切换诊断。无需原图。 |
| `demo` | 读取 KITTI 原图，比较 YOLOX-S 整图与分块，对两套检测各跑 5 种跟踪配置。将组合方法渲染成带框、编号和历史轨迹的视频。 |
| `all` | 顺序运行上述两部分。 |
| `test` | 运行单元测试。准备跟踪权重后可执行真实模型测试。 |

- 本机已有环境和数据。用 `.\run.ps1 -Mode all -ReuseDetections` 复用已有检测框，重新跟踪和评测。改了检测器时去掉该参数。只看一段用 `.\run.ps1 -Mode demo -Sequences '0002'`。同名实验会更新对应输出。
- 默认演示序列为 `0002` 和 `0014`。下载脚本按需读取 KITTI ZIP 内的指定帧，校验大小和 CRC，中断后可重跑。网络限制下可选 `-Direct` 直连图像服务器，`-Jobs 12` 调整图像下载并发。首次在线安装可用 `.\scripts\setup.ps1 -IndexUrl https://pypi.tuna.tsinghua.edu.cn/simple`。
- 解释器、依赖、缓存、原始数据和结果分别写入 `.tools/`、`.venv/`、`.cache/`、`data/`、`outputs/`。环境为 Python 3.12.10、PyTorch 2.6.0、OpenCV 4.13、TrackEval 1.3.0。直接运行 Python 模块前先执行 `. .\scripts\env.ps1`，只影响当前 PowerShell 进程。
- 完整离线包附带 Python 安装包、依赖安装包、选定数据和权重。解压至短路径后运行 `.\scripts\setup.ps1 -Offline`，再执行 `.\run.ps1 -Mode all -ReuseDetections`。普通源码 ZIP 和 Git 仓库需先联网获取这些依赖。
- 完成环境准备后执行 `. .\scripts\env.ps1` 和 `python scripts/verify_outputs.py`，交叉核对每个序列的帧数、指标和身份切换明细。完整演示生成后，加 `--videos` 可逐帧回读四段视频。

## 复现与两项关联改动

固定[作者提供的检测框](https://github.com/Guepardow/TWiX)及权重，测试 KITTI Car 验证集 9 段共 2,981 帧。Gate 在匈牙利匹配前排除低分配对，并允许暂不匹配。Adaptive 在漏检较久且多个候选分数接近时提高恢复旧编号的门槛。使用 TrackEval 的序列联合指标，跟踪精度按 0–100 标度，IDSW 表示身份切换次数。

| 匹配方法 | HOTA ↑ | IDF1 ↑ | MOTA ↑ | IDSW ↓ | 断轨次数 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 相邻帧 IoU | 84.5338 | 90.8983 | 96.5558 | 139 | 32 |
| C-TWiX 原版 | 89.2662 | 98.6096 | 98.2249 | 16 | 32 |
| 加 Gate | 89.2441 | 98.5832 | 98.2647 | 13 | 32 |
| 加 Adaptive | **89.2825** | **98.6229** | 98.2514 | 14 | 32 |
| 同时启用 | 89.2533 | 98.5964 | **98.2912** | **11** | 32 |

组合方法比原版少 5 次身份切换，HOTA 降低 0.0129 分。变化集中在两段。0002 的 IDSW 从 3 降到 1，HOTA 从 82.1152 升到 82.1871。0014 的 IDSW 从 7 降到 4，HOTA 从 85.6230 降到 85.2145。只有少数匹配决策改变，不宜据此推断在其他场景都有效。

下图跟随 KITTI 标注的 14 号车。原版仅在第 129 帧换了编号，产生两次身份切换。每次事件可在 [switches.csv](outputs/results/permatrack_val/switches.csv) 中追溯。

![0002 第 128 至 130 帧，原版与组合方法的编号变化](outputs/figures/case_0002.png)

## 从图像开始检测

两种输入共用 YOLOX-S 及 0.50 置信度阈值。分块方案使每帧进入网络两次，保留较多远处车辆的像素。下表用相同的 Gate + Adaptive 跟踪器比较。检测 AP50 是本项目根据 KITTI Tracking 标注计算的诊断值，和 KITTI Object 排行榜 AP_R40 的口径不同。它没有参与上面的 9 段复现。

| 序列与输入 | 精确率 % | 召回率 % | AP50 | 跟踪 HOTA | IDSW | 检测耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0002 整图 | 95.85 | 20.80 | 40.13 | 25.5478 | 7 | 114.4 秒 |
| [0002 分块](outputs/demo/0002_tiled.mp4) | 97.40 | 37.50 | 66.32 | 39.7635 | 7 | 184.5 秒 |
| 0014 整图 | 97.73 | 52.31 | 64.42 | 46.8805 | 3 | 40.4 秒 |
| [0014 分块](outputs/demo/0014_tiled.mp4) | 90.23 | 67.40 | 77.13 | 57.6565 | 5 | 84.8 秒 |

在 [0002 的 233 帧](outputs/results/detection_0002/summary.csv)中看到漏检后，增加左右分块，再将参数原样用于 [0014 的 106 帧](outputs/results/detection_0014/summary.csv)。分块在两段都提高了召回率和跟踪 HOTA，但 0014 的误报从 5 增加到 30。计时基于本机 OpenCV CPU 4 线程，包括读取原图和推理。视频按原序列 10 帧/秒回放。

另一个问题是相同检测框下，关联改动是否依然有效。对 [0014 整图](outputs/results/yolox_val_0014/summary.csv)，原版 C-TWiX 到组合方法的 IDSW 从 1 增到 3，HOTA 从 48.8018 降到 46.8805。对 [0014 分块](outputs/results/tiled_val_0014/summary.csv)，IDSW 均为 5，HOTA 从 57.1768 升到 57.6565。[0002 整图](outputs/results/yolox_val_0002/summary.csv)和[分块](outputs/results/tiled_val_0002/summary.csv)的 IDSW 都维持 7 次。作者检测框上的身份切换收益未在这两段自检测中重现。

## 代码与产物

| 路径 | 内容 |
| --- | --- |
| [scripts](scripts) | 本地环境、预训练模型、检测框、标注和原图准备 |
| [detector.py](src/vehicle/detector.py) 与 [tracker.py](src/vehicle/tracker.py) | 检测、分块合并、在线双阶段关联、两项改动 |
| [experiment.py](src/vehicle/experiment.py) 与 [events.py](src/vehicle/events.py) | 运行不同方法、调用 TrackEval、对照逐次切换总数 |
| [detection_eval.py](src/vehicle/detection_eval.py) | 检测匹配、忽略区处理、精度召回率曲线 |
| [outputs/results](outputs/results) | 汇总指标、逐段指标、逐次事件和检测曲线原始数据 |
| [outputs/figures](outputs/figures) | 消融对照、身份切换案例、检测精度召回率曲线 |
| `outputs/runs/<实验>/<方法>/data/` | 重新运行后生成的逐帧 KITTI 轨迹文本 |
| `outputs/demo/` | 整图和分块视频及预览图。仓库收录两段分块演示，整图对照可本地重建。 |

## 来源与使用范围

- Mehdi Miah 等，*Learning Data Association for Multi-Object Tracking using Only Coordinates*，[论文](https://arxiv.org/abs/2403.08018)与[上游实现](https://github.com/Guepardow/TWiX/tree/3cff9cce39fe77eca78c2a2662aa655cd3215e7c)。原始网络和 [MIT 许可证](src/vehicle/vendor/LICENSE)保存在 `src/vehicle/vendor/`。
- 车辆检测模型来自 [OpenCV Zoo YOLOX](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox)，跟踪评测与标注包来自 [TrackEval](https://github.com/JonathonLuiten/TrackEval)。程序按需下载，第三方资源各自保留原许可。
- [KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/) 由 A. Geiger、P. Lenz、R. Urtasun 等提供。演示视频、预览和案例图在原始图像上添加裁剪、检测框、身份编号或轨迹，沿用 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)，仅供非商业教学研究，同许可共享。
