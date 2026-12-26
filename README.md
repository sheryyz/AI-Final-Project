# KITTI 道路场景车辆检测与多目标跟踪

**组内交接**　[预览 10 页 PDF](outputs/delivery/KITTI车辆检测与多目标跟踪_组内交接.pdf)　[下载 Word](outputs/delivery/KITTI车辆检测与多目标跟踪_组内交接.docx?raw=1)　[项目完成情况](knowledge/PROGRESS.md)　[全部材料索引](outputs/delivery/README.md)

需要答辩素材可直接查看 [8 段视频](outputs/demo/)和[13 张截图](outputs/demo/stills/)。要复核每帧的编号，请[下载跟踪结果包](outputs/delivery/tracking-results.zip?raw=1)。也可[下载完整仓库](https://github.com/sheryyz/AI-Final-Project/archive/refs/heads/main.zip)，在本地打开 `outputs/figures/share/index.html` 阅读组内分享页。

给定一段行车视频，先逐帧找出车辆，再为跨帧出现的同一辆车分配持续的编号。项目对应《人工智能原理与技术》第 1 题。采用 [TWiX 原论文](https://www.sciencedirect.com/science/article/pii/S0031320324009208) 的 C-TWiX 方法，复现 KITTI Car 验证集上的推理和评测，另接入 YOLOX-S 从原图检测。均使用公开预训练权重，Windows x64 CPU 可运行。

[九段实验分析](knowledge/VALIDATION.md) · [交互分析页](outputs/figures/validation.html) · [算法与评测口径](knowledge/METHOD.md) · [项目进度](knowledge/STATE.md)

## 新增车辆重连实验

**[26 秒重连对照](outputs/demo/reconnect_support.mp4)** · [首轮三项组合视频](outputs/demo/reconnect.mp4) · [实验记录与复现](knowledge/RECONNECT.md) · [首轮 11 组结果](outputs/results/reconnect_val/summary.csv) · [补充实验结果](outputs/results/gap_support_val/summary.csv)

在相同 YOLOX-S 分块候选上，加入低分框辅助续接、卡尔曼运动约束和动态轨迹保留。先在 12 段开发集上冻结参数，再用 9 段验证集评测。查看首轮结果后，另做一项探索性实验，在失联后仅保留运动预测的正向加分。以下均为九段合并结果。

| 方案 | HOTA ↑ | IDF1 ↑ | 换号 ↓ | 断轨 ↓ | 误报 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原版 C-TWiX | 65.30 | 80.03 | 54 | 179 | 280 |
| 旧版 Gate + Adaptive | 65.11 | 79.27 | 53 | 179 | 280 |
| 首轮三项组合，输出续接框 | 66.98 | 80.51 | 49 | 127 | 411 |
| 补充实验，仅输出高分框 | 65.45 | 80.00 | 35 | 179 | 280 |
| 补充实验，输出续接框 | 67.33 | 81.51 | 39 | 128 | 406 |

补充实验输出续接框时，比原版多 395 次命中、少 15 次换号，也多 126 次误报。仅输出高分框时，低分框只更新内部状态。补充规则在开发集上比首轮多 8 次换号，仍需在新场景检验。原来的九段检测表格和演示视频保持不变。

![首轮三项跟踪改动和对照实验](outputs/figures/reconnect_ablation.png)

## 早期同屏对比视频

**[43 秒答辩版](outputs/demo/defense_comparison.mp4)** · [39 秒原速完整序列](outputs/demo/0008_comparison.mp4) · [讲解时间点和重建步骤](knowledge/VIDEO.md) · [逐帧记录](outputs/demo/comparison_frames.csv)

两版均为 1080p 无声 MP4。建议下载后全屏播放。答辩版第 5 秒开始放大远处的两辆车，第 15 秒观察部分遮挡的银色车。第 23 秒起固定检测输入，比较两种跟踪方法。**第 32 秒暂停**，左侧红车的编号从 12 变成 16，右侧始终保持 13。第 35 秒回到九段汇总。

[![序列 0008 的两辆远车，左侧虚线表示漏检，右侧实线显示检测框与分数](outputs/demo/defense_comparison.jpg)](outputs/demo/defense_comparison.mp4)

## 九段完整验证

将 2,981 张原图分别送入 YOLOX-S 整图和重叠分块检测器，每套预测框都接入 IoU、C-TWiX 原版、Gate、Adaptive 和组合方法。作者提供的 PermaTrack 预测框作为另一组参考输入。下方演示视频及两段 CPU 对照实验保留最初版本。

固定 C-TWiX 原版，分块使 HOTA 从 49.80 升至 65.30。九段检测召回率全部提高，净新增的 1,563 次命中里，小型框贡献了 1,165 次。与此同时，分块的误报和换号次数都增加了。换成同样的分块输入，组合关联改动比原版少 1 次身份切换，HOTA 低 0.19 分。两类改动要分别评价。

| 自检测输入 | 检测精确率 | 检测召回率 | 诊断 AP50 | 跟踪方法 | HOTA | IDF1 | IDSW |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 整图 | 94.72% | 54.92% | 71.53 | C-TWiX | 49.80 | 62.82 | 32 |
| 分块 | 95.32% | 75.63% | 84.59 | C-TWiX | 65.30 | 80.03 | 54 |
| 整图 | 94.72% | 54.92% | 71.53 | Gate + Adaptive | 49.68 | 62.72 | 33 |
| 分块 | 95.32% | 75.63% | 84.59 | Gate + Adaptive | 65.11 | 79.27 | 53 |

[检测汇总](outputs/results/detection_val/summary.csv) · [整图跟踪](outputs/results/yolox_val/summary.csv) · [分块跟踪](outputs/results/tiled_val/summary.csv) · [交叉分组](outputs/results/strata)

![按遮挡和框高分别比较召回及找回和丢失的观测](outputs/figures/full_recall.png)

下载或解压仓库后，直接用浏览器打开 [validation.html](outputs/figures/validation.html) 即可离线切换序列、检测方式和跟踪器，查看分组样本数、召回率与身份切换。GitHub 网页默认展示 HTML 源文件。逐项说明见[完整验证记录](knowledge/VALIDATION.md)。

## 从哪里开始

在项目根目录打开 PowerShell。新机器先安装一次项目环境。

```powershell
.\scripts\setup.ps1
.\run.ps1 -Mode replay
.\run.ps1 -Mode test
```

| 命令选项 | 作用 |
| --- | --- |
| `replay` | 用仓库中冻结的 18 份 YOLOX-S 预测重跑九段的跟踪、评测、分层分析及图表。首次仍需获取标注和作者的跟踪权重及检测框。 |
| `full` | 下载并核对 2,981 帧，从原图开始跑九段整图和分块检测，随后执行上述评测。默认 OpenCV CPU。 |
| `tracking` | 准备作者权重、PermaTrack 框和标注，跑完整 9 段验证集、5 种跟踪配置及身份切换诊断。无需原图。 |
| `demo` | 读取 KITTI 原图，比较 YOLOX-S 整图与分块，对两套检测各跑 5 种跟踪配置。将组合方法渲染成带框、编号和历史轨迹的视频。 |
| `video` | 从九段实验结果和 0007、0008 原图生成并校验两段同屏视频。先用 `.\scripts\setup.ps1 -Video` 安装编码器，详见[视频说明](knowledge/VIDEO.md)。 |
| `tune` | 读取开发集的分块预测，在 12 段共 5,027 帧上比较 8 组候选与原版，按预设规则冻结参数。 |
| `reconnect` | 使用仓库的冻结参数和九段预测执行 11 组跟踪实验，核查换号事件、输出框来源及分层计数，更新两张对照图。可跳过 `tune`。 |
| `support` | 使用相同的冻结参数，在开发集和验证集复现失联后只保留正向运动加分的补充实验。 |
| `all` | 保留早期用法，顺序运行 `tracking` 和 `demo`。九段自检测请用 `full`。 |
| `test` | 运行单元测试。准备跟踪权重后可执行真实模型测试。 |

- 本次九段采用 Intel 核显。可先执行 `.\scripts\setup.ps1 -IntelGpu`，再执行 `.\run.ps1 -Mode full -Device GPU -Curl -Jobs 12`。CPU 路线不需要安装 OpenVINO。两条路线都用相同的模型、预处理、阈值及后处理。存在浮点误差，复核已发布数字优先用 `replay`。
- 九段检测中断时可用 `-Mode full -Device GPU -ReuseDetections` 续跑，同一批缓存须来自同一个后端。改了检测器时去掉复用开关。重跑会更新同名输出，单独保留希望对比的实验。若 `replay` 检测到本地预测与仓库快照不同，会保留本地数据并停止。
- 只看一段用 `.\run.ps1 -Mode demo -Sequences '0002'`。可用 `.\run.ps1 -Mode all -ReuseDetections` 复用早期两段独立的 CPU 缓存。
- 默认演示序列为 `0002` 和 `0014`。下载脚本按需读取 KITTI ZIP 内的指定帧，校验大小和 CRC，中断后可重跑。网络限制下可选 `-Direct` 直连图像服务器，`-Jobs 12` 调整图像下载并发。首次在线安装可用 `.\scripts\setup.ps1 -IndexUrl https://pypi.tuna.tsinghua.edu.cn/simple`。
- 解释器、依赖、缓存、原始数据和结果分别写入 `.tools/`、`.venv/`、`.cache/`、`data/`、`outputs/`。环境为 Python 3.12.10、PyTorch 2.6.0、OpenCV 4.13、TrackEval 1.3.0。直接运行 Python 模块前先执行 `. .\scripts\env.ps1`，只影响当前 PowerShell 进程。
- 历史九段离线包只覆盖早期实验。当前 GitHub 下载版包含预测、结果和交接材料，首次复跑仍需联网获取依赖、标注及权重。只读文档和本地播放视频无需安装环境。
- 执行 `. .\scripts\env.ps1` 和 `python scripts/verify_outputs.py --full` 校验全量表、分组分母、PR 曲线积分、身份切换及配对明细。有原图时可加 `--inputs` 核对 PNG 与缓存。有完整的两段 CPU 演示时可加 `--videos` 逐帧回读四段视频。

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

## 早期两段 CPU 实验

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
| [comparison.py](src/vehicle/comparison.py) 与 [comparison_data.py](src/vehicle/comparison_data.py) | 同帧对齐、按标注查找检测与编号、放大和视频编码 |
| [reconnect.py](src/vehicle/reconnect.py) 与 [motion.py](src/vehicle/motion.py) | 低分框辅助续接、卡尔曼运动约束与动态轨迹保留 |
| [reconnect_experiment.py](src/vehicle/reconnect_experiment.py) 与 [reconnect_audit.py](src/vehicle/reconnect_audit.py) | 开发集选型、九段对照、标注车辆换号前后的区间核查 |
| [outputs/demo](outputs/demo) | 四段同屏对比、逐帧记录、答辩截图和早期 0002、0014 的整图及分块演示 |
| [outputs/delivery](outputs/delivery) | 交接文档、逐帧结果压缩包和面向组员的材料索引 |

## 来源与使用范围

- Mehdi Miah 等，*Learning Data Association for Multi-Object Tracking using Only Coordinates*，[论文](https://arxiv.org/abs/2403.08018)与[上游实现](https://github.com/Guepardow/TWiX/tree/3cff9cce39fe77eca78c2a2662aa655cd3215e7c)。原始网络和 [MIT 许可证](src/vehicle/vendor/LICENSE)保存在 `src/vehicle/vendor/`。
- 车辆检测模型来自 [OpenCV Zoo YOLOX](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox)，跟踪评测与标注包来自 [TrackEval](https://github.com/JonathonLuiten/TrackEval)。程序按需下载，第三方资源各自保留原许可。
- [KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/) 由 A. Geiger、P. Lenz、R. Urtasun 等提供。演示视频、预览和案例图在原始图像上添加裁剪、检测框、身份编号或轨迹，沿用 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)，仅供非商业教学研究，同许可共享。
