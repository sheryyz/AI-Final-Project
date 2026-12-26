# 项目续接记录

更新于 2026-12-26。先阅读 [九段实验记录](VALIDATION.md)、[运行说明](../README.md) 和 [方法细节](METHOD.md)，再查看 `git status --short --branch`。本机如有 `knowledge/LOCAL.md`，其中记录本地交付位置和最近一次远端核验。换会话后依靠文件续接，不假定能读取旧聊天。

## 当前进度

- 2026-12-26 完成交接归档。先读[组内材料索引](../outputs/delivery/README.md)和[完成情况](PROGRESS.md)。10 页 Word 与 PDF、[在线分享页](https://kitti-brief-04ccceb81f924f72.stableanvil64.chatgpt.site/)的[离线副本](../outputs/figures/share/index.html)、[调研笔记](../车辆检测与跟踪论文调研.md)、8 个视频和 13 张同屏截图均可从仓库获取。实验版本固定在 `5b77a4c`，未更改算法和指标。正式报告与 PPT 由组员继续完成。
- [逐帧结果包](../outputs/delivery/tracking-results.zip)含 359 份自主检测轨迹、45 份作者框实验的编号表、118 份 TrackEval 报表和 4 份早期 CPU 预测。归档时已核对 59 组运行的逐段和汇总指标，验证 ZIP CRC 与内部文件。未包含原图、原始标注、第三方模型和本机配置。再次核查可执行 `.\run.ps1 -Mode test`、`python scripts/verify_outputs.py --full --videos`、`python scripts/verify_comparison.py` 及 `python scripts/verify_comparison.py --reconnect`。本次 61 项测试和 8 段视频回读通过。

- 最新进展见[车辆重连实验](RECONNECT.md)。固定 YOLOX-S 分块检测，低分辅助续接、运动一致性和动态保留已完成。开发集为 12 段、5,027 帧。按预设规则选定 `w25_m100_l18`，首轮 11 组使用九段原有预测，结果在 [reconnect_val](../outputs/results/reconnect_val)。`full` 的 HOTA 66.9790，IDF1 80.5058，换号 49，误报 411。原版分别为 65.3007、80.0266、54、280。
- 查看首轮结果后又做了[补充实验](../outputs/results/gap_support_val)，失联后只允许运动加分，没改冻结参数。`support` 为 67.3250、81.5136、39、406，`support_state` 为 65.4515、79.9970、35、280。两者输出框不同。开发集补充方案换号 104 次，首轮 96 次。该改法需在新场景验证。视频见[首轮](../outputs/demo/reconnect.mp4)和[补充实验](../outputs/demo/reconnect_support.mp4)，均为 26 秒。
- `.\run.ps1 -Mode tune`、`-Mode reconnect`、`-Mode support` 分别用于开发集选型、首轮验证和复跑补充实验。已通过 61 项测试、主实验 1,760 行分层和 609 次换号事件核查，补充实验逐帧高分框与原版对齐。新视频可用 `python scripts/verify_comparison.py --reconnect` 核验。旧版 43 秒答辩视频中的改进方法仍是 Gate + Adaptive。
- 新增 [43 秒答辩版](../outputs/demo/defense_comparison.mp4) 与 [39 秒原速版](../outputs/demo/0008_comparison.mp4)。先读[视频知识库](VIDEO.md)，其中有讲解时间点、实验输入与重建步骤。第 32 秒的红车换号来自 0007 的同分块输入，不能把这个案例当作九段的普遍结论。检测和跟踪参数、预测与原始统计表保持不变。
- 本轮通过 41 项测试、`.\scripts\setup.ps1 -Offline -Video` 和 `python scripts/verify_comparison.py`。两段 MP4 共 2,460 帧，均为 1920×1080、H.264、30 fps、无音轨。三个放大片段的 65 个源帧保存在[逐帧记录](../outputs/demo/comparison_frames.csv)中，慢放与停帧不重复计数。
- 用户选定的两项扩展均已完成。用原先的 YOLOX-S 模型重新跑齐 9 段共 2,981 张原图，整图、分块各一套预测，全部用 Intel Iris Xe 和 OpenVINO FP32。统一配置重跑包含早期 0002 和 0014。分组按当前帧遮挡 0、1、2 与标注框高 < 40、40 至不足 80、≥ 80 像素交叉，7,549 次有效观测。没有新增训练或调参。
- 自检测主表在 [detection_val](../outputs/results/detection_val)、[yolox_val](../outputs/results/yolox_val)、[tiled_val](../outputs/results/tiled_val)，配对与分层在 [strata](../outputs/results/strata)，[交互页](../outputs/figures/validation.html) 可离线查看。分块召回率由 54.92% 到 75.63%，小型框净增加 1,165 次，部分遮挡小型框获益最大。严重遮挡小型框仅检出 27.04%。
- 原版 C-TWiX 固定时，分块使九段 HOTA 从 49.8018 到 65.3007，但 IDSW 从 32 到 54。比较相同检测输入时，Gate + Adaptive 对整图 IDSW 为 32 → 33，对分块为 54 → 53。作者框上减少 31.25% 的结果不可外推到自检测或遮挡重连。
- 运行 `.\run.ps1 -Mode replay` 从仓库预测快照重跑原九段评测，或 `.\run.ps1 -Mode full -Device GPU -Curl -Jobs 12` 从图像开始。CPU 可去掉 `-Device GPU`。旧 `-Mode all` 专门保留给早期实验。GPU 依赖由 `.\scripts\setup.ps1 -IntelGpu` 安装。原始图像、权重和环境不入 Git，`outputs/predictions/` 内验证集有 18 个模型预测 NPZ 和 9 个元数据文件，`reconnect_dev/` 另存 12 个分块预测及元数据。
- 九段实验已用 `python scripts/verify_outputs.py --full --inputs --videos` 核验 480 行检测分组、2,400 行跟踪分组、160 行配对数据、全部图像 CRC、两套检测缓存与原有 4 段视频。运行脚本前先 `. .\scripts\env.ps1`。

## 范围和决定

- 课程为《人工智能原理与技术》，截图要求在 2027 年 1 月 10 日之前小组提交。选择课程第 1 题的第二个讨论方案，完成 KITTI 车辆检测 + 多目标跟踪，留给组员撰写报告与 PPT。选题笔记中的其余论文和轨迹预测不在当前范围。
- 以 C-TWiX 为主，复现预训练推理及 KITTI Car 验证集评测。Gate 和 Adaptive 属于关联阶段的课程改动，分开和组合评估。未重新训练，未跑隐藏测试集。跟踪运行在 CPU 上，演示采用提前渲染的视频。
- 保持 Windows 项目自包含。原图、缓存、权重、本地环境和运行目录留在项目目录下。Git 中保留源码、脚本、说明、结果 CSV、图表、预测快照、逐帧结果包、四段早期演示和四段同屏对照。没有上传原始数据、权重或机器凭据的需要。

## 历史记录 · 作者框复现和早期两段 CPU 演示

1. 用作者 PermaTrack 框对 0002、0006、0007、0008、0010、0013、0014、0016、0018 共 2,981 帧执行五种配置。两轮跑出的跟踪精度和事件数一致。见 [汇总](../outputs/results/permatrack_val/summary.csv) 和 [逐序列](../outputs/results/permatrack_val/sequences.csv)。
2. C-TWiX 原版 HOTA 89.2662，IDSW 16。两项改动组合 HOTA 89.2533，IDSW 11，Frag 始终 32。Adaptive 单独启用的 HOTA 最高，89.2825。组合改动的身份切换减少只来自 0002、0014。0014 同时出现 HOTA 下滑，需保留这一结果。
3. [案例图](../outputs/figures/case_0002.png)跟随原标注车辆 14，在第 128–130 帧分别展示 11 → 16 → 11 和 11 → 11 → 11。使用的是 PermaTrack 框，不能和视频中 YOLOX-S 的编号对应。
4. YOLOX-S 在 0002（233 帧）及 0014（106 帧）上执行整图和重叠分块，合计 339 张不同图像。两种输入均分别完成检测评价、五种跟踪配置和组合方法视频。目录名 `detection_序列号`、`yolox_val_序列号`、`tiled_val_序列号` 用于区分。检测结果和计时见 [README](../README.md)。分块先在 0002 上探索，在 0014 上原样沿用，这两段不代表整套验证集。
5. 初版含 19 项测试，本轮新增 18 项。环境检查用 `python -m pip check`。
6. 改动检测器后请重算缓存。改动关联时可以复用检测框。若研究新参数，请把实验放在 `training_minus_val` 并与当前表分开。已有表中 `tracking_fps` 只计跟踪，含检测的实际演示速度要单独记录。

### 初期两段自检测结论

分块使 0002 召回率从 20.80% 提升到 37.50%，0014 从 52.31% 提升到 67.40%，但 0014 误报从 5 个上升到 30 个。两段在组合跟踪器下的 HOTA 都比整图高。换用 YOLOX-S 并未重现 PermaTrack 的 IDSW 改进。尤其 0014 整图中，C-TWiX 原版为 1 次，组合方法为 3 次。不可把跟踪改进和检测改进的效果相加。

## 发布核验

目标为 [sheryyz/AI-Final-Project](https://github.com/sheryyz/AI-Final-Project)。以 `git rev-parse HEAD` 和 `git ls-remote origin refs/heads/main` 一致为准。若仓库已新增同学的文件，先查看远端历史并保留其工作。不要强推。
