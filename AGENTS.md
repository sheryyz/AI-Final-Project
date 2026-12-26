# 项目续接

进入本项目时先读 [知识库](knowledge/STATE.md)、[九段实验](knowledge/VALIDATION.md)、[运行说明](README.md) 和 `git status --short --branch`。新会话通过这些文件恢复本地事实，聊天上下文不会自动复制。

- 当前范围为课程第 1 题的第二方案。KITTI 车辆检测 + C-TWiX 多目标跟踪。用户将报告和 PPT 留给组员。不要把历史选题笔记中的备选功能当作待办。
- 用户要求尽量只使用当前项目文件夹。Windows 工作路径为 `D:\大作业`。命令行先执行 `. .\scripts\env.ps1`，再用本项目的 Python。把新下载、环境、日志、临时文件和结果分别放在本项目的 `data/`、`.tools/`、`.venv/`、`.cache/`、`outputs/`。不修改全局 Python、系统代理、Git 全局配置。
- 保留既有实验，新增实验单独命名。复现使用作者 PermaTrack 框；自检测使用 YOLOX-S。分开标注输入、序列范围、运行参数与指标。9 段 val 只用于评测，调参使用 training_minus_val。不得把作者参考值当实测或从测试集选择参数。
- 推送目标为 `https://github.com/sheryyz/AI-Final-Project`。使用普通快进推送，检查远端，避免覆盖同学的工作。大数据、第三方权重、用户信息与凭据不提交。以远端分支实际 SHA 核实发布状态。
- 实际改动后更新 `knowledge/STATE.md`，记下验证命令、输出路径、已知限制和剩余工作。
- 九段自检测的主要结果是 `detection_val`、`yolox_val`、`tiled_val` 和 `strata`。后缀含 0002 或 0014 的早期 CPU 实验分开保留。仓库 `outputs/predictions/` 只含我们计算的预测和配置摘要。使用 `.\run.ps1 -Mode replay` 可重放评测，改动检测器之后应运行 `-Mode full`，避免覆盖基准快照。
- 新跟踪实验见 [车辆重连记录](knowledge/RECONNECT.md)。`-Mode tune` 在 training_minus_val 上选型，`-Mode reconnect` 用冻结参数重放九段。区分 `state_only` 和 `full` 的输出框口径，旧版 `both` 始终指 Gate + Adaptive。原有 43 秒视频使用旧版。
