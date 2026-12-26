# 组内交接与实验材料

项目完成了 KITTI 车辆检测和多目标跟踪。实验版本为 [5b77a4c](https://github.com/sheryyz/AI-Final-Project/tree/5b77a4c6c1e63b866346146e4ed19ee7870dca82)。交接文档内的链接固定在这个版本。正式报告、PPT 和最终提交由小组另行整理。

## 按分工取材

| 用途 | 入口 | 阅读建议 |
| --- | --- | --- |
| 快速了解进度 | [GitHub 文字版](../../knowledge/PROGRESS.md)、[在线分享页](https://kitti-brief-04ccceb81f924f72.stableanvil64.chatgpt.site/) | 看第 1 题要求、实验对照和剩余工作。下载整个仓库后也可以双击 [index.html](../figures/share/index.html) 离线读正文，保留同目录 CSS 与截图。 |
| 交接与报告 | [在线预览 PDF](KITTI车辆检测与多目标跟踪_组内交接.pdf)、[下载可编辑 Word](KITTI车辆检测与多目标跟踪_组内交接.docx?raw=1) | 共 10 页。第 2–7 页是方法与结果，第 8 页是视频讲解，第 9–10 页是复核与分工。 |
| 查阅论文 | [选题阶段调研](../../车辆检测与跟踪论文调研.md)、[算法说明](../../knowledge/METHOD.md) | 区分论文作者报告的数值和本组实测值。 |
| 准备图表 | [检测与跟踪图](../figures/)、[13 张视频截图](../demo/stills/)、[九段交互页](../figures/validation.html) | 交互页是早期九段实验，下载后用浏览器打开。补充重连数据单独见下表。 |
| 核对数据 | [实验结果目录](../results/)、[检测预测快照](../predictions/)、[下载逐帧结果 ZIP](tracking-results.zip?raw=1) | 报告中的整体值取各实验 summary.csv 的 COMBINED_SEQ，逐序列值取 sequences.csv。 |
| 复跑代码 | [环境与命令](../../README.md#从哪里开始)、[重连实验](../../knowledge/RECONNECT.md) | 保留原始副本。脚本重新运行时会更新同名输出。 |

## 视频与相应实验

| 视频 | 对应材料 | 展示内容 |
| --- | --- | --- |
| [补充试验，26 秒](../demo/reconnect_support.mp4) | [原表](../results/gap_support_val/summary.csv)、[逐帧记录](../demo/reconnect_support_frames.csv)、[第 19 秒](../demo/stills/support-19s.png) | 0018 白车重新出现后保留 ID 21。support 的 HOTA 为 67.3250，换号 39 次。35 次换号属于仅输出高分框的 support_state。 |
| [首轮改进，26 秒](../demo/reconnect.mp4) | [11 组对照](../results/reconnect_val/summary.csv)、[逐帧记录](../demo/reconnect_frames.csv)、[播放说明](../demo/playback-reconnect.txt) | full 的 HOTA 为 66.9790，换号 49 次。 |
| [早期对比，43 秒](../demo/defense_comparison.mp4)、[0008 原速，39 秒](../demo/0008_comparison.mp4) | [检测表](../results/detection_val/summary.csv)、[逐帧记录](../demo/comparison_frames.csv)、[播放说明](../demo/playback-video.txt) | 展示远处车辆与部分遮挡车辆的检测效果。红车案例使用旧版 Gate + Adaptive。 |
| 0002 的[整图](../demo/0002.mp4)与[分块](../demo/0002_tiled.mp4)，0014 的[整图](../demo/0014.mp4)与[分块](../demo/0014_tiled.mp4) | [0002 检测](../results/detection_0002/summary.csv)、[0014 检测](../results/detection_0014/summary.csv) | 早期两段 CPU 实验。对应预览图在视频同目录，文件名后缀为 .jpg。 |

## 逐帧结果 ZIP 的内容

解压到空目录即可查看。包内提供 README.txt 和 SHA256SUMS.txt。按 11 个实验目录归档，保留 59 组方法运行的评测明细和汇总。

- 359 份自检测跟踪结果保存在 `outputs/runs/<实验>/<方法>/data/`，第 1、2 列为帧号与轨迹编号。开发集 0017 的 11 个空文件表示没有跟踪输出。
- 45 份作者框实验的关联结果在 `permatrack_val/<方法>/ids/`，保留帧号、帧内输出行序与预测编号。需要完整坐标时在项目根目录执行 `.\run.ps1 -Mode tracking`。
- 118 份 TrackEval 导出文件包括每组方法的 car_summary.txt 和 car_detailed.csv。
- 4 份早期 CPU 检测结果在 `early_cpu/`。完整实验的 30 份预测另存于仓库的 [outputs/predictions](../predictions/)。

仓库不包含第三方权重、原始图像、标注包和本地环境。按[原图下载脚本](../../scripts/fetch_images.py)和[标注与权重脚本](../../scripts/fetch_tracking.py)按需获取。历史离线包对应早期版本，不建议用作本次提交材料。

原始图像来自 [KITTI](https://www.cvlibs.net/datasets/kitti/)，由 A. Geiger、P. Lenz、R. Urtasun 等提供。视频、截图和预览经本组裁切、放大、变速或标注，遵循 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)。
