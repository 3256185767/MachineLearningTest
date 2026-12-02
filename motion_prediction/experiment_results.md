# Penn Action 二维姿态预测实验结果

日期：2026-11-09。用户手动完成 20 轮训练；随后用保存的 `best.pt` 重跑验证集，并对官方测试集执行一次最终评估。训练和测试都采用 10 帧历史预测未来 10 帧、12 个共有身体关节；使用 `split_seed42.json` 的视频级固定划分。最佳检查点位于 `results/motion_prediction/forecast_gru_seed42/best.pt`，SHA-256 为 `8eb20f1bb64d4f9de07f57070687277a7a3c9946ef74443a7ff57013928f4386`。

验证集共 3,969 个合格窗口：

- 最后姿态保持：MPJPE 10.79 px，双髋 ADE 7.41 px，FDE 12.38 px。
- 常速度外推：MPJPE 11.79 px，双髋 ADE 7.88 px，FDE 15.05 px。
- GRU 最佳检查点（第 20 轮）：MPJPE **9.68 px**，归一化 MPJPE 0.06260，双髋 ADE **5.48 px**，FDE **9.35 px**。相对最后姿态保持，MPJPE 下降约 10.3%，双髋 ADE 下降约 26.0%。

官方测试集共 32,574 个合格窗口，最终一次评估：MPJPE **9.25 px**，归一化 MPJPE **0.05844**，双髋 ADE **5.33 px**，FDE **9.06 px**。测试集没有用于选择轮次或调整阈值。

原始记录：[训练历史](../results/motion_prediction/forecast_gru_seed42/history.json)、[验证指标](../results/motion_prediction/forecast_gru_seed42/val_metrics.json)、[测试指标](../results/motion_prediction/forecast_gru_seed42/test_metrics.json)、[曲线图](../results/motion_prediction/forecast_gru_seed42/training_curves.png)。训练损失从 0.03112 降至 0.00390；验证 MPJPE 从 15.15 px 降至 9.68 px，最后一轮为最优。测试误差低于验证误差只能说明这次固定划分上的差异，不据此判断模型在真实视频上更准确。

结果限制：只统计满足窗口长度、每帧至少 6 个可见关节、历史末帧双髋可见的样本；测试集中 1,068 个视频有 785 个形成了合格窗口。窗口高度重叠，32,574 不是独立视频样本数。像素指标会随人物图像尺度变化；训练输入来自人工标注的 Penn Action 骨架，真实视频中检测器产生的骨架存在域差异，仍需单独做演示和误差分析。
