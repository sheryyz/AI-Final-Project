# 项目续接记录

更新于 2026-12-26。先阅读 [运行说明](../README.md) 和 [方法细节](METHOD.md)，再查看 `git status --short --branch`。本机如有 `knowledge/LOCAL.md`，其中记录本地交付位置和最近一次远端核验。换会话后依靠文件续接，不假定能读取旧聊天。

## 范围和决定

- 课程为《人工智能原理与技术》，截图要求在 2027 年 1 月 10 日之前小组提交。选择课程第 1 题的第二个讨论方案，完成 KITTI 车辆检测 + 多目标跟踪，留给组员撰写报告与 PPT。选题笔记中的其余论文和轨迹预测不在当前范围。
- 以 C-TWiX 为主，复现预训练推理及 KITTI Car 验证集评测。Gate 和 Adaptive 属于关联阶段的课程改动，分开和组合评估。未重新训练，未跑隐藏测试集。CPU 环境下，演示采用提前渲染的视频。
- 保持 Windows 项目自包含。原图、缓存、权重、本地环境和逐帧输出均留在项目目录下。Git 中保留源码、脚本、说明、结果 CSV、图表及两段带标注的演示。没有上传原始数据、权重或机器凭据的需要。

## 已有证据

1. 用作者 PermaTrack 框对 0002、0006、0007、0008、0010、0013、0014、0016、0018 共 2,981 帧执行五种配置。两轮跑出的跟踪精度和事件数一致。见 [汇总](../outputs/results/permatrack_val/summary.csv) 和 [逐序列](../outputs/results/permatrack_val/sequences.csv)。
2. C-TWiX 原版 HOTA 89.2662，IDSW 16。两项改动组合 HOTA 89.2533，IDSW 11，Frag 始终 32。Adaptive 单独启用的 HOTA 最高，89.2825。组合改动的身份切换减少只来自 0002、0014。0014 同时出现 HOTA 下滑，需保留这一结果。
3. [案例图](../outputs/figures/case_0002.png)跟随原标注车辆 14，在第 128–130 帧分别展示 11 → 16 → 11 和 11 → 11 → 11。使用的是 PermaTrack 框，不能和视频中 YOLOX-S 的编号对应。
4. YOLOX-S 在 0002（233 帧）及 0014（106 帧）上执行整图和重叠分块，合计 339 张不同图像。两种输入均分别完成检测评价、五种跟踪配置和组合方法视频。目录名 `detection_序列号`、`yolox_val_序列号`、`tiled_val_序列号` 用于区分。检测结果和计时见 [README](../README.md)。分块先在 0002 上探索，在 0014 上原样沿用，这两段不代表整套验证集。
5. 运行入口为 `run.ps1`。开发时先执行 `. .\scripts\env.ps1`。测试用 `.\run.ps1 -Mode test`，准备权重后共 19 项。核查 CSV 和本机四个视频用 `python scripts/verify_outputs.py --videos`。环境检查用 `python -m pip check`。
6. 改动检测器后请重算缓存。改动关联时可以复用检测框。若研究新参数，请把实验放在 `training_minus_val` 并与当前表分开。已有表中 `tracking_fps` 只计跟踪，含检测的实际演示速度要单独记录。

### 自检测结论

分块使 0002 召回率从 20.80% 提升到 37.50%，0014 从 52.31% 提升到 67.40%，但 0014 误报从 5 个上升到 30 个。两段在组合跟踪器下的 HOTA 都比整图高。换用 YOLOX-S 并未重现 PermaTrack 的 IDSW 改进。尤其 0014 整图中，C-TWiX 原版为 1 次，组合方法为 3 次。不可把跟踪改进和检测改进的效果相加。

## 发布核验

目标为 [sheryyz/AI-Final-Project](https://github.com/sheryyz/AI-Final-Project)。以 `git rev-parse HEAD` 和 `git ls-remote origin refs/heads/main` 一致为准。若仓库已新增同学的文件，先查看远端历史并保留其工作。不要强推。
