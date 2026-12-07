# 人体行为识别与二维姿态预测

机器学习综合实践课程项目，覆盖静态行为识别和视频姿态预测。

- **静态行为识别**用 ResNet18 根据 Willow Actions 图片中选定的人物框判断七类动作。同一个人可以有多个动作标签。
- **未来姿态预测**在 Penn Action 和 NTU 120 二维骨架上训练相同结构的双层 GRU，每层隐藏维度为 128。模型接收同一人物过去 10 帧的 12 个身体关节位置及有效性，预测未来 10 帧的二维坐标。RGB 视频由 Keypoint R-CNN 提取骨架，再按人物轨迹送入 GRU。

[课程设计报告](课程设计报告初稿.docx) · [实验与交接记录](团队同步进度.md) · [姿态预测详细说明](motion_prediction/README.md)

## 实验结果

- **Willow Actions** 的官方测试共 632 个人物样本。使用已知人物框时，ResNet18 的非插值 mAP 为 **80.73%**，Micro-F1 为 **71.63%**，Macro-F1 为 **70.62%**。[测试指标](results/willow_resnet18_seed42/test/metrics.json) · [单标签子集混淆矩阵](results/willow_resnet18_seed42/test/confusion_matrix_single_label.png)
- **Penn Action** 的人工标注骨架测试含 32,574 个可评分窗口，Penn GRU 的平均关节位置误差（MPJPE）为 **9.25 像素**。[测试指标](results/motion_prediction/forecast_gru_seed42/test_metrics.json)
- **NTU 120 二维骨架**测试按官方跨人协议划分，留出的 53 名受试者共提供 2,302,661 个可评分窗口。NTU GRU、姿态保持、匀速外推和 Penn GRU 的归一化 MPJPE 分别为 **3.11%**、4.53%、4.57% 和 8.48%。四者使用相同的有效目标关节，误差以历史末帧的可见身体跨度为单位。[最终测试](results/motion_prediction/ntu120/official_test/comparison.json) · [逐预测步误差图](results/motion_prediction/ntu120/official_test/horizon_errors.png)
- **RGB 视频验证**使用 6 段 Penn 验证视频的 235 个共用窗口。两套模型使用相同的检测骨架。Penn GRU 和 NTU GRU 的 MPJPE 分别为 **11.98 像素**和 **19.20 像素**。演示窗口据此默认加载 Penn GRU。[RGB 对照](results/motion_prediction/ntu120/rgb_validation_comparison.json) · [片尾预测示例](results/motion_prediction/visual_tail_1763.png)

mAP 衡量动作分类。MPJPE 衡量关节坐标误差，数值越低越好。人工骨架评估和 RGB 检测骨架评估使用各自的输入与评分范围。

## 环境

已验证 Windows 11、PowerShell、Conda `pytorch` 环境，Python 3.10.21、PyTorch 2.14.0+cu126、torchvision 0.29.0+cu126 和 RTX 4060 Laptop 8 GB。以下命令从仓库根目录执行，使用已安装 CUDA 版 PyTorch 和 torchvision 的 `pytorch` 环境。

```powershell
conda activate pytorch
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

PyTorch 和 torchvision 作为环境依赖单独安装。训练和演示默认使用 CUDA；支持 `--allow-cpu` 的入口可用 CPU 调试。

## 启动演示

GitHub 仓库提供代码、报告、实验记录和示例，原始数据与模型检查点在本地准备。可以从团队获取匹配的检查点，或用下方命令自行训练。

### 图片动作分类

默认使用 `results/willow_resnet18_seed42/best.pt`。

```powershell
python visual_test.py
```

选择图片或打开摄像头，在预览区拖框选择目标人物，再点击识别。窗口会显示七类动作得分，支持保存 PNG 和 JSON。也可用 `--checkpoint` 指定同一架构的其他检查点。

### 视频骨架预测

视频窗口需要本地权重文件。

- Penn GRU 放在 `results/motion_prediction/forecast_gru_seed42/best.pt`。
- NTU GRU 放在 `results/motion_prediction/ntu120/forecast_gru_seed42/best.pt`，可通过顶部按钮切换。
- Keypoint R-CNN 放在 `姿态识别/weights/keypointrcnn_resnet50_fpn_coco-fc266e95.pth`。[torchvision 检测权重](https://download.pytorch.org/models/keypointrcnn_resnet50_fpn_coco-fc266e95.pth)

```powershell
python motion_visual_test.py
```

点击“打开完整人体示例”或选择本地视频，再点击“开始 / 继续”。绿色表示当前检测骨架，紫色表示所选未来帧的 GRU 预测，橙色表示临时姿态保持。右侧显示轨迹和预测状态。暂停后可切换未来步数或保存 PNG 和 JSON。顶部按钮切换 Penn GRU 和 NTU GRU，切换后当前视频从头播放。

手工训练到独立目录的模型可通过 `--checkpoint` 加载。姿态预测窗口会校验检查点与本仓库对应划分的哈希。

## 复现实验

下列训练命令由使用者手动启动。示例写入 `results/repro/` 下的独立目录，便于与已保存的课程实验对照。

### 1. Willow Actions

从作者页面取得并解压数据，确保根目录为 `dataset/Willow_Actions/willowactions/`，包含 `JPEGImages/`、`Annotations/` 和 `ImageSets/Action/`。[数据来源](https://www.di.ens.fr/willow/research/stillactions/) · [数据核验记录](results/willow_audit/audit_report.md)

```powershell
python scripts/audit_willow.py --seed 42 --output-dir results/repro/willow_audit
python run_experiment.py train --model resnet18 --epochs 20 --batch-size 32 --workers 0 --seed 42 --manifest-dir results/repro/willow_audit --output-dir results/repro/willow_resnet18
```

训练用 ImageNet 预训练初始化，将人物框扩大至 1.5 倍并补边缩放到 224×224。以验证 mAP 选择 `best.pt`。模型固定后可对该次复现实验执行最终测试。

```powershell
python run_experiment.py evaluate --checkpoint results/repro/willow_resnet18/best.pt --manifest-dir results/repro/willow_audit
```

### 2. Penn Action

```powershell
python scripts/download_penn_action.py
python scripts/audit_penn_action.py --extract
python -m motion_prediction.forecast train --epochs 20 --batch-size 128 --seed 42 --output-dir results/repro/penn_gru
python -m motion_prediction.forecast evaluate --set val --checkpoint results/repro/penn_gru/best.pt --output-dir results/repro/penn_gru
```

数据准备会保留 Penn 的人工标注并导出 12 个共有身体点。训练复用仓库中固定的视频级划分，使用历史末帧双髋中心和可见关节跨度完成归一化，以验证 MPJPE 选择检查点。[数据核验](motion_prediction/dataset_audit.md) · [Penn 划分](results/motion_prediction/split_seed42.json)

### 3. NTU 120 二维骨架

准备本项目的 COCO-17 二维骨架转换包 `dataset/ntu_coco17_2d.zip`。训练入口会核对它与固定划分中的 SHA-256。原始 NTU RGB+D 120 的 3D 骨架需要转换后才能适用这里的二维读取格式。复现保存的结果需要与记录哈希一致的转换包。[NTU 数据来源](https://rose1.ntu.edu.sg/dataset/actionRecognition/) · [转换包核验](results/motion_prediction/ntu120/audit.json) · [NTU 划分](results/motion_prediction/ntu120/split.json)

```powershell
python -m motion_prediction.ntu_train --epochs 20 --batch-size 128 --train-stride 5 --seed 42 --output-dir results/repro/ntu_gru
python -m motion_prediction.ntu_compare --set val --checkpoint results/repro/ntu_gru/best.pt --penn-checkpoint results/repro/penn_gru/best.pt --output-dir results/repro/ntu_comparison
```

NTU GRU 从随机初始化开始训练，训练窗口步长为 5，验证和最终测试的主要结果使用逐帧窗口。复现对照需要两套权重。已发布的 NTU 最终测试与原始权重哈希绑定，可直接查看结果 JSON。以下命令从仓库中的结果文件重绘曲线。

```powershell
python -m motion_prediction.plot_ntu_results
```

## 代码与附件

- Willow 分类的数据读取、训练、评估和预测。[src/](src/) · [run_experiment.py](run_experiment.py)
- 骨架导出、跟踪、GRU 训练与评估。[motion_prediction/](motion_prediction/)
- 数据下载、核验和预处理。[scripts/](scripts/)
- 已保存的实验指标、曲线和示例。[results/](results/)
- [模型与训练方案](motion_prediction/模型与训练方案总结.md) · [NTU 训练曲线](results/motion_prediction/ntu120/forecast_gru_seed42/training_curves.png) · [NTU 骨架回放示例](results/motion_prediction/ntu120/preview/replay.mp4)

安装依赖后可先运行骨架模块的回归测试。完整测试还会读取 Willow 图像和人物清单，需先按上文准备数据。

```powershell
python -m unittest tests.test_forecast tests.test_ntu_train_data tests.test_video_checkpoints -v
python -m unittest discover -s tests -v
```
