# 二维骨架序列数据准备

本目录准备姿态预测所需的数据和训练入口；用户已完成 20 轮 GRU 训练，2026-11-09 已用最佳检查点完成一次官方测试集评估。结果见 [experiment_results.md](experiment_results.md)。Penn Action 的 13 点原始 `.mat` 标注保留在数据目录；`common12/` 只导出双方共有的肩、肘、腕、髋、膝、踝 12 点。官方 `train` 标记必须原样保留。预测实验先从官方训练视频按视频 ID 和固定种子分验证集，再切滑动窗口；官方测试视频仅用于最终评估。

本次下载核验结果见 [dataset_audit.md](dataset_audit.md)。实际标签以 `train=1` 表示训练、`train=-1` 表示测试。

## 用 NTU 骨架检验 Penn GRU

在项目根目录运行以下命令。第一条 Python 命令读取 `dataset/ntu_coco17_2d.zip`，核验压缩包、索引和官方异常名单，按人划分序列。第二条加载已有 Penn 检查点，在 NTU 验证组按固定种子对喝水、起立、挥手各抽 6 段，用 CUDA 完成短时推理。

```powershell
conda activate pytorch
python -m motion_prediction.ntu_manifest --archive "dataset\ntu_coco17_2d.zip" --seed 42
python -m motion_prediction.ntu_preview --archive "dataset\ntu_coco17_2d.zip" --actions 1 9 23 --per-action 6 --seed 42
```

划分沿用 NTU RGB+D 120 官方跨人协议，从 53 位训练人员中随机留出 5 位验证，另 53 位留作测试。同一登记表演者的所有机位归入同一组。序列进入候选清单须满足至少 20 帧，并通过官方异常名单筛选。逐帧关节可用性在读取时检查。[官方划分](https://arxiv.org/pdf/1905.04757#page=5) · [官方异常名单](https://github.com/shahroudy/NTURGB-D/blob/master/Matlab/NTU_RGBD120_samples_with_missing_skeletons.txt) · [本地审计](../results/motion_prediction/ntu120/audit.json) · [候选清单](../results/motion_prediction/ntu120/split.json)

输入使用 COCO-17 的 5～16 号身体关节。包内第三列的生成规则待核实，本轮约定分值 `>= 1.0` 且坐标有限的点可用，可通过 `--min-score` 调整。每个窗口使用历史末帧的双髋中心和可见身体点最大跨度，把历史和未来换算到同一尺度。这个变换可抵消整段共用的平移和正比例缩放。给 Penn 权重的输入与目标同步交换六对左右点，回放中的 `L` 和 `R` 还原为 NTU 的腕部标签。现有材料能核对关节名称和顺序，解剖学左右还需原始 RGB 对照。[适配器](ntu_adapter.py)

默认过去 10 帧预测未来 10 帧，每隔 20 帧取一个窗口。历史每帧至少有 6 个有效点且历史末帧双髋有效时，GRU、保持最后姿势和匀速外推共享同一个输入。指标将三种方法在同一批有效未来关节上的二维欧氏距离分别取平均。`mpjpe_normalized = 0.05` 表示平均误差为历史末帧身体跨度的 5%。每类回放优先展示双腕可见、历史中腕部移动较明显的窗口，选片仅影响展示。灰色为历史，蓝色为 NTU 后续骨架，橙色为 Penn GRU 预测。6 FPS 用于慢放。[误差和样本明细](../results/motion_prediction/ntu120/preview/metrics.json) · [骨架回放](../results/motion_prediction/ntu120/preview/replay.mp4) · [第 10 帧预测对照](../results/motion_prediction/ntu120/preview/replay.png)

## 用 NTU 数据训练同结构 GRU

在 NTU 验证集上，直接迁移的 Penn GRU 平均关节误差为身体跨度的 8.99%，姿态保持为 4.56%，匀速外推为 4.69%。本实验复用原来的双层 GRU（隐藏维度 128），从随机初始化开始在 NTU 训练组上训练，以验证组的归一化 MPJPE 选择最佳轮次。通过训练后的 GRU 与已有 Penn GRU 的比较，可以衡量原结构在 NTU 上重新训练后能缩小多少差距。[上轮全量验证](../results/motion_prediction/ntu120/penn_gru_all_validation/metrics.json)

在项目根目录运行。数据读取和窗口核查可以单独执行，训练由用户在本机启动。

```powershell
conda activate pytorch
python -m motion_prediction.ntu_train --epochs 20 --batch-size 128 --train-stride 5 --seed 42
python -m motion_prediction.ntu_compare --checkpoint results/motion_prediction/ntu120/forecast_gru_seed42/best.pt
```

仍使用 12 个身体关节和 10 帧历史预测未来 10 帧。训练默认每隔 5 帧取一个窗口，以减少重叠样本和每轮时长。验证使用全量逐帧滑窗，关节顺序、分值阈值、历史尺度与上一轮一致。对照工具在同一批窗口和有效目标上比较 NTU GRU、Penn GRU、姿态保持、匀速外推，同时汇总步长 1 和步长 20 的结果。

本机建议使用 CUDA、AMP、批大小 128 和 `num_workers=0`。读取程序按序列缓存坐标和掩码，在取样时构造窗口。数据核查结果保存在 `results/motion_prediction/ntu120/gru_data_check_seed42/data_coverage.json`。若要复查数据，可运行 `python -m motion_prediction.ntu_train --prepare-only --output-dir <新目录>`。训练保存到 `results/motion_prediction/ntu120/forecast_gru_seed42/`，其中包含训练配置、数据覆盖、逐轮指标和 `best.pt`。再次训练时可用 `--output-dir` 指定新目录。对照结果写入 `results/motion_prediction/ntu120/gru_comparison/comparison.json`。

正式测试使用 NTU 官方跨人划分留出的 53 名受试者。评估时校验验证报告中的两套固定权重、划分和压缩包，并让四种方法共享目标关节掩码。再次运行会读取已有的最终结果。[正式测试结果](../results/motion_prediction/ntu120/official_test/comparison.json)

```powershell
python -m motion_prediction.ntu_compare --set test
```

## 环境与运行

交互式视频测试窗口（布局参照根目录 `visual_test.py`）：

```powershell
conda activate pytorch
python motion_visual_test.py
```

窗口加载本地 Keypoint R-CNN 与 GRU 后，点击“打开完整人体示例”或“选择视频”，再点击“开始 / 继续”。绿色显示当前检测，紫色显示 GRU 预测，橙色显示临时采用的姿态保持。播放结束时可切换未来步数、保存当前 PNG 与 JSON，或从头播放。

顶部的 **Penn GRU** 和 **NTU GRU** 按钮可切换两套已训练权重。播放中先暂停，切换后当前视频会回到开头，点击开始即可重新预测。窗口默认加载 Penn GRU。在现有 6 段 Penn 验证视频上，两套模型使用同一批检测骨架和目标关节，Penn GRU 的平均关节误差为 11.98 像素，NTU GRU 为 19.20 像素。[RGB 对照记录](../results/motion_prediction/ntu120/rgb_validation_comparison.json)

实时 GRU 使用同一人物连续 10 帧的检测。当前帧至少需要 6 个有效关节和可见的双髋。过去 9 帧中最多允许 2 帧只有 1～5 个有效关节，这些帧仍按实际掩码输入。模型暂时缺少输入时，窗口按源帧号取出上次 GRU 仍覆盖的未来步数。例如第 41 帧给出了第 42～51 帧的预测，到第 44 帧还能查看 +1～+7。旧预测到期后，若仍观察到同一人物，窗口可用当前可见关节作姿态保持。人物关联不确定或出现新轨迹时会清除旧预测。

保存的 JSON 记录训练数据集 `training_dataset`、权重哈希 `checkpoint_sha256`、预测方法 `forecast_method`、生成预测的帧号 `forecast_origin_frame_index`、预测所属轨迹 `forecast_track_id` 以及关节掩码 `forecast_valid`。姿态保持的缺失关节坐标填零，绘制时用掩码过滤。`requested_future_offset` 为所选步数，`display_future_offset` 为实际显示步数，`display_target_frame_index` 为对应的目标帧号。JSON 的绝对帧号从 0 开始，窗口从 1 开始显示。[示例末帧画面](../results/motion_prediction/visual_tail_1763.png) · [对应预测](../results/motion_prediction/visual_tail_1763.json)

```powershell
conda activate pytorch
python scripts/download_penn_action.py
python scripts/audit_penn_action.py --extract
python motion_prediction/export_video.py "姿态识别/results/2026-11-02 12-57-17_pose.mp4" --max-frames 120 --output results/motion_prediction/demo120
python motion_prediction/validate_export.py results/motion_prediction/demo120
python -m unittest tests.test_motion_prediction -v
```

## 预测实验准备与手动训练

```powershell
conda activate pytorch
python -m motion_prediction.prepare_forecast
python -m motion_prediction.forecast baseline --set val --baseline last_pose
python -m motion_prediction.forecast baseline --set val --baseline constant_velocity
python -m unittest tests.test_forecast -v

# 下列命令记录本次完整训练与评估的复现方法；训练由用户手动完成。
python -m motion_prediction.forecast train --epochs 20 --batch-size 128 --seed 42
python -m motion_prediction.forecast evaluate --set val --checkpoint results/motion_prediction/forecast_gru_seed42/best.pt
# 官方测试集评估已在 2026-11-09 执行一次，不再用于调参：
python -m motion_prediction.forecast evaluate --set test --checkpoint results/motion_prediction/forecast_gru_seed42/best.pt
python -m motion_prediction.plot_training
```

默认以帧数定义 10 帧历史、10 帧未来，不假设 Penn Action 有统一 FPS。`split_seed42.json` 保存按视频 ID 划分的 1,132 个训练、126 个验证、1,068 个官方测试视频及窗口参数。每帧至少 6 个身体点可见，历史末帧双髋可见，并仅用历史末帧双髋中心和可见关节点跨度进行归一化；缺失点以 0 加掩码输入，目标损失只计算可见点。这筛出 33,294 个训练、3,969 个验证、32,574 个测试窗口；部分视频因长度或可见性不足没有合格窗口，结果不能视为全部原始帧的性能。

模型是双层 GRU，直接预测未来 10 帧的 12 点坐标。以验证集归一化 MPJPE 选择 `best.pt`，保存逐 epoch 的 `history.json`。MPJPE 是所有可见关节的平均欧氏距离；hip ADE/FDE 分别是双髋中心在未来所有帧/最后一帧的平均位移误差，像素数值来自样本归一化尺度还原。验证集无需训练基线：最后姿态保持的 MPJPE 为 10.79 像素、hip ADE 为 7.41 像素；常速度外推分别为 11.79、7.88 像素。训练和测试的原始指标见 `results/motion_prediction/forecast_gru_seed42/`，曲线见 `training_curves.png`。

本机 4060 8 GB 推荐 `batch-size 128`、AMP（训练代码自动启用）、DataLoader `num_workers=0`、`pin_memory=True`。若显存不足，可降到 64。无 CUDA 时仅可传 `--allow-cpu` 调试；完整实验应使用 CUDA。

## RGB 视频接入验收

原来的 `2026-11-02 12-57-17_pose.mp4` 只拍到上半身，导出的 12 个共有身体点每帧仅 4 点有效，双髋都不可见，因此没有满足训练条件的历史窗口。`predict_video.py` 会明确拒绝这种输入，不会伪造预测。

为验证完整链路，从固定验证集的视频 `1763` 的前 60 张原始 RGB 图片制作了演示 MP4（播放帧率人为设为 25，仅用于渲染，不能推断数据集原始 FPS），再用原有 Keypoint R-CNN 提取骨架，最后由训练好的 GRU 预测。复现命令：

```powershell
conda activate pytorch
python -m motion_prediction.make_validation_video --video-id 1763 --frames 60
python motion_prediction/export_video.py results/motion_prediction/penn_val_1763.mp4 --max-frames 60 --output results/motion_prediction/penn_val_1763_poses
python -m motion_prediction.predict_video results/motion_prediction/penn_val_1763_poses --ground-truth dataset/Penn_Action/common12/1763.npz --output results/motion_prediction/penn_val_1763_forecast
```

结果见 [video_integration.md](video_integration.md)及[多视频诊断](validation_diagnostics.md)。原始导出保留 COCO-17 和索引 5～16 的 `common12`；验证视频表明 COCO 与 Penn 的左右点口径相反，因此 `predict_video.py` 在送入 Penn 训练模型前显式交换六对左右点，并在输出 JSON 记录映射。该工具只根据历史有效点和轨迹 ID 选择窗口；未来帧与人工标注只用于事后对照。输出 `.npz` 保存逐窗口未来坐标、历史／未来帧号及轨迹 ID；`.json` 保存条件和对照误差；`_comparison.mp4` 以品红色显示预测、绿色显示人工标注。对于没有人工标注的视频，不传 `--ground-truth`，绿色仅代表未来检测器结果，不能当作真值。

跳绳和网球发球两个失败样本的步长、双髋偏差和检测分数分析见 [failure_modes.md](failure_modes.md)。

复现六视频诊断（不重新训练，不使用官方测试集）：

```powershell
python -m motion_prediction.validation_batch
python -m motion_prediction.analyze_validation
python -m motion_prediction.analyze_failure_modes
```

下载脚本在 `dataset/Penn_Action/` 留存官方 `Penn_Action.tar.gz`、`source.json`。核验脚本解压到同一目录，写入 `audit.json`，逐视频检查帧数、13 点坐标和可见性维度、边界框维度、训练／测试标记、图片数，以及孤立标签或图片目录；异常在 `anomalies` 中列出。`common12/<视频ID>.npz` 存储 `[T,12,2]` 像素坐标、可见性、帧号、官方训练标记。原始 `.mat` 不改写。

`export_video.py` 复用 `姿态识别/main.py` 中的 Keypoint R-CNN 加载、推理、去重和骨架连线定义，默认使用其本地权重。需要 CUDA；只有调试才可传 `--allow-cpu`。默认处理前 120 帧，可用 `--max-frames` 调整。演示 MP4 原先已经画过骨架，因此这次输出只验证流程、格式和人物 ID，不能据此判断新姿态估计的精度。

## 输出格式

`<prefix>.npz` 包含：

- `keypoints` `[T,17,2]`：COCO-17 的 x/y，单位为原视频像素，左上角为原点；无效点是 NaN。
- `keypoint_scores`、`valid` `[T,17]`：关键点置信度及经阈值和图像边界筛选的布尔掩码。
- `boxes` `[T,4]`：人物框 `x1,y1,x2,y2`，缺失帧全为 NaN。
- `track_ids`、`frame_indices`、`timestamps_s`、`observed` `[T]`：轨迹 ID、零起始帧号、秒时间戳、是否成功观测。缺失帧 ID 为 -1、置信度为 0、掩码为 false。时间戳为视频报告的帧率所换算，仅用于该视频；Penn Action 不假设统一帧率。
- `common12_keypoints` `[T,12,2]`、`common12_scores`、`common12_valid` `[T,12]`：COCO 索引 5～16 的共有身体点。

`<prefix>.json` 记录源视频、实际视频帧率、图像大小、阈值、关节顺序、单位和缺失／切轨事件。`<prefix>_overlay.mp4` 展示目标框、骨架和轨迹 ID。首帧选合格候选中面积最大的人；后续同时要求边界框 IoU 和关节位移满足阈值，近似打平的候选视为歧义。漏检或关联失败会写缺失帧并结束旧轨迹；下一次观测分配新 ID，不跨缺失帧拼接不同人物。

## 本机 4060 8 GB

视频推理逐帧进行，没有训练 batch 或 DataLoader。默认输入由模型按 torchvision 内部规则缩放，当前 8 GB 显存可运行。一次只跑一个 GPU 任务。核验代码不占用 GPU。

## 来源与使用

[Penn Action 官方页面](https://dreamdragon.github.io/PennAction/)列出 2326 个序列、15 类动作、13 点关节、逐帧标签及引用论文，下载链接指向宾夕法尼亚大学服务器。页面未列出明确的许可文本；本项目保留来源和引用，不重新发布原始包。需要公开发布数据或成果时应先向数据维护者确认条款。
