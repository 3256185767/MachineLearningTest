# 人体行为识别与姿态预测

Willow Actions 的 ResNet18 已完成训练和官方测试，非插值 mAP 为 80.73%。Penn Action 与 NTU 120 的双层 GRU 已完成骨架预测训练和最终测试，并接入可切换权重的视频演示。[团队同步与实验结果](团队同步进度.md) · [姿态预测说明](motion_prediction/README.md)

在 `pytorch` 环境执行 `python motion_visual_test.py` 打开骨架预测演示。下文记录 Willow Actions 静态分类的复现流程。

## 环境与复现

使用现有 Conda `pytorch` 环境。已验证 Python 3.10.21、PyTorch 2.14.0+cu126、torchvision 0.29.0+cu126 和 RTX 4060 Laptop 8 GB；不修改现有 CUDA 依赖。
初期代码检查包括数据和指标回归测试、两张训练图片的随机初始化模型 CUDA/AMP 前向计算，以及内存中的检查点序列化。实际训练和最终测试指标保存在 `results/willow_resnet18_seed42/`。

在 PowerShell 执行：

```powershell
conda activate pytorch
Set-Location -LiteralPath 'D:\学习资料\大3上\机器学习与数据挖掘\实验\大作业'
& 'C:\Users\Y9000P\anaconda3\envs\pytorch\python.exe' -B scripts/audit_willow.py --seed 42
```

`requirements.txt` 记录额外依赖，本机已有这些包，未执行安装。若在另一台机器缺少依赖，可在目标环境运行：

```powershell
& 'C:\Users\Y9000P\anaconda3\envs\pytorch\python.exe' -m pip install -r requirements.txt
```

torch、torchvision 沿用已验证的 CUDA 构建，不通过此文件重新安装。

## 数据和结果

- `dataset/Willow_Actions/`：官方原始 ZIP、解压结果与来源说明。
- `scripts/audit_willow.py`：可重复执行的数据核验；不改动原始图片、标注或划分。
- `run_experiment.py`：train / evaluate / predict 三个入口。
- `src/dataset.py`：人物清单、上下文裁剪、补边及训练增强。
- `src/models.py`、`src/train.py`：ResNet18 和训练流程。
- `src/metrics.py`、`src/evaluate.py`、`src/predict.py`：指标、最终评估及预测。
- `tests/test_pipeline.py`：不启动训练的回归检查。
- [核验报告与读取方案](results/willow_audit/audit_report.md)。
- `results/willow_audit/audit_summary.json`：结构化核验结果。
- `results/willow_audit/{train,val,test}_manifest.jsonl`：以人物为单位的完整样本清单。
- `results/willow_audit/class_names.json`：固定类别顺序。
- `results/willow_audit/class_counts.csv`：各划分每类正标签数。
- `results/willow_audit/*.png`：类别分布、训练集人物框及裁剪对照。

JSONL 中 `image_path`、`annotation_path` 相对于 `dataset/Willow_Actions/willowactions/`。人物编号只在 XML 的 person 对象中计数；全部原标签保留为七维向量。

## 手动训练

以下命令以项目根目录为工作目录。正式训练由你手动启动；Agent 运行 1 epoch smoke test 也需单独同意。

```powershell
conda activate pytorch
Set-Location -LiteralPath 'D:\学习资料\大3上\机器学习与数据挖掘\实验\大作业'
& 'C:\Users\Y9000P\anaconda3\envs\pytorch\python.exe' run_experiment.py train --model resnet18 --epochs 20 --batch-size 32 --workers 0 --seed 42
```

首次手动训练默认获取 ImageNet 预训练权重，缓存于项目 `weights/checkpoints/`。如果下载失败，程序会报错，不会静默切换为随机初始化。
从头训练对照需明确指定 `--weights none`，并使用新的输出目录。

默认配置：

- 人物框宽高扩大 1.5 倍并裁到图片边界；等比例保留内容，灰色补边成正方形，再缩放为 224×224。
- ImageNet 均值/标准差归一化；训练集使用随机水平翻转和轻度颜色变化，验证/测试预处理固定。
- 全网络微调，七维 logits，BCEWithLogitsLoss + sigmoid，固定阈值 0.5。
- AdamW，学习率 1e-4，weight decay 1e-4；CosineAnnealingLR，默认 20 epochs。
- 用验证集非插值 mAP 最大值选择 `best.pt`。并列时保留较早轮次。训练过程只读取 train/val，不读取 test。
- epoch 与 batch 双层 tqdm；显示 loss、top1_hit。top1_hit 指最高分动作属于真实动作集合，不是多标签完全匹配准确率。
- 不支持断点续训；非空输出目录会被拒绝，避免覆盖旧结果。新的试验用 `--output-dir results/不同名称`。

示例：

```powershell
# 人物框 1.0 倍对照，仍使用独立的运行目录
& 'C:\Users\Y9000P\anaconda3\envs\pytorch\python.exe' run_experiment.py train --crop-scale 1.0 --output-dir results/willow_resnet18_crop1
# 整图输入对照（同图不同人物可能得到相同输入，解释结果时需说明）
& 'C:\Users\Y9000P\anaconda3\envs\pytorch\python.exe' run_experiment.py train --view image --output-dir results/willow_resnet18_image
```

这些示例不会被自动执行。先完成基线，再决定是否开展对照实验。

## 最终测试：方案确定后执行一次

确认验证集上的模型选择和超参数后再运行：

```powershell
& 'C:\Users\Y9000P\anaconda3\envs\pytorch\python.exe' run_experiment.py evaluate --checkpoint results/willow_resnet18_seed42/best.pt
```

测试继承检查点的输入尺寸、裁剪、类别顺序、AMP、阈值和随机种子；不允许通过测试入口更改这些实验设置。
同时检查训练/验证清单哈希、类别顺序和测试集的图片隔离。原始数据应保持不变，如需修改标签先重新审计并建立新实验。

每个运行目录创建 `test/evaluation_state.json`。同一检查点已成功评估时，再次运行只提示读取已有结果，不重复推理。
不同检查点、正在运行或失败的测试记录会阻止直接重跑；若被中断，先检查状态和现有 `predictions.csv`，不要通过删除记录反复调测试成绩。

指标定义：

- `map`：sklearn 非插值 AP 的类别平均值，主指标。无正样本类别的 AP 为 null，并记录有效类别数；Willow 官方测试七类均有正样本。
- `map_voc11`：与作者代码定义对应的 11 点插值 AP 均值，分数相同时保留清单顺序。与现代 AP 分开保存。
- `micro_f1`、`macro_f1`、`exact_match_accuracy`：阈值 0.5 的多标签指标，包含测试全部 632 个人物；完全匹配准确率要求所有标签都一致。
- `single_label_subset`：仅对 631 个单标签测试人物计算 argmax Accuracy、Macro-F1、分类报告和混淆矩阵；明确排除 1 个双标签人物，不能冒充全量成绩。
- 完整多标签测试仍保留 action0934#1 的两个正标签，另提供每类二分类混淆矩阵与分类报告。
- 作者报告的 Accuracy 是类别平均准确率，本项目单标签子集的 overall accuracy 不与它直接混比。

性能记录包括参数量、检查点大小、峰值 CUDA allocated 显存、评估总耗时和吞吐。
该耗时包含加载、预处理、传输、前向、loss 和进度输出，**不是纯模型推理延迟**。

## 单图预测

### 窗口式图片 / 摄像头测试

在项目根目录运行：

```powershell
conda activate pytorch
& 'C:\Users\Y9000P\anaconda3\envs\pytorch\python.exe' visual_test.py
```

默认加载 `results/willow_resnet18_seed42/best.pt`，使用 CUDA，不训练、不重复官方测试集评估。
摄像头依赖 `opencv-python`，已加入 requirements.txt 并安装到本机 pytorch 环境。

1. **图片**：点击“选择图片”，在预览区拖框选定人物，点击“识别当前图片 / 帧”。程序按检查点配置扩大人物框并预处理；也可明确勾选“整图识别”。
2. **摄像头**：选择设备编号（通常从 0 开始），点击“打开摄像头”。拖框后单次识别，或勾选“连续识别”。“停止 / 保留当前帧”停止采集并保留最后画面。没有自动人物检测或跟踪，人物移动后需重新框选；它是逐帧静态动作分类，不是时序动作模型。
3. **模型**：下拉框列出 results 下的 best.pt，也可浏览其他 .pt，点击“加载模型”。当前架构工厂支持 ResNet18，可切换不同实验的 ResNet18 检查点；任意外部权重、其他架构或纯 state_dict 文件不直接兼容，会显示错误。不会伪装成支持尚未实现的模型。
4. **结果**：右侧显示上一次实际识别帧、达到训练阈值的标签和全部类别得分。实时左侧画面与右侧识别帧可能相差少量时间。得分不是校准概率，也可能没有类别达到阈值。
5. **保存**：点击“保存结果 PNG + JSON”，保存实际识别帧、人物框、得分图，以及模型路径、阈值、区域坐标等信息。摄像头启动前不会访问设备，预览默认不写入磁盘。

摄像头打不开时，检查 Windows 相机权限、设备编号、其他软件是否占用；可将后端从“自动”改为 DirectShow 或 MSMF 再试。
加载与推理在后台工作线程中进行，摄像头在单独采集线程读取；连续识别间隔约 0.5 秒，实际频率受推理耗时影响，不堆积历史帧。
关闭窗口或停止采集会请求释放摄像头。摄像头驱动阻塞时，释放须等待当前读取返回。

可通过 `--checkpoint 路径` 指定默认模型。CUDA 不可用时，仅显式 `--allow-cpu` 才允许 CPU 调试。
本次已通过窗口创建、默认检查点加载、CUDA 图片识别、PNG 导出和模拟摄像头释放检查；未实际开启摄像头，设备与权限情况需本机首次点击确认。

### 命令行预测

人物模型默认需要指定目标人物框，四个数为 **1-based、两端包含** 的 `xmin ymin xmax ymax`，程序再按训练时的 crop scale 扩大。
下面使用训练图片仅演示调用方式，不是独立泛化测试：

```powershell
& 'C:\Users\Y9000P\anaconda3\envs\pytorch\python.exe' run_experiment.py predict --checkpoint results/willow_resnet18_seed42/best.pt --image dataset/Willow_Actions/willowactions/JPEGImages/action0004.jpg --bbox 1 1 252 368
```

替换成独立图片及其人物框即可预测。也可显式加 `--whole-image` 把整张输入视作目标区域，但可能与人物裁剪训练分布不同；当前没有自动人物检测器。
输出按分数排序的七类结果和阈值以上的标签；sigmoid 分数不保证已校准，也可能没有标签超过阈值。
可用 `--output results/prediction_001.json` 保存，已有同名文件不会覆盖。

## 输出与性能设置

默认运行目录为 `results/willow_resnet18_seed42/`：

- `config.json`、`environment.json`、`manifest_hashes.json`：实验与输入记录。
- `best.pt`：验证集 mAP 最优模型及对应参数、类别顺序、预处理配置。
- `metrics.json`：最优轮次的**验证集**指标，含 `split=val`。
- `history.json`、`summary.csv`、`training_curves.png`：逐轮 loss、top1_hit、验证 mAP、学习率与耗时。
- `training_status.json`：完成/失败状态、完成轮数、耗时及显存。
- `test/metrics.json`、`test/predictions.csv`：手动最终测试后才生成的真实测试结果。
- `test/classification_report.json`、两类混淆矩阵 PNG、`top1_error_examples.png`：评估后的报告和图；没有 top1 错误时不生成错误示例图。

Willow 基线在 RTX 4060 Laptop 8 GB 上使用 batch 32、workers 0 和 CUDA AMP 完成了训练。若更换模型或输入配置后显存不足，可用 batch 16 或 8，并选择新的输出目录。
DataLoader 在 CUDA 下启用 pin_memory；张量使用 non_blocking 传输。只有 workers > 0 才启用 persistent_workers 和 prefetch_factor=2。
确认 Windows 多进程稳定后可逐次试 workers 4、8，以实际每轮耗时为准，不追求 GPU 利用率必须 100%。不要同时运行多个 GPU 大训练。

默认固定随机种子并开启 cuDNN benchmark。数据划分保持官方不变，但 CUDA 数值结果不承诺逐位一致；严格复现可加 `--deterministic`，它关闭 benchmark 并启用确定性算法，可能降低速度。
`--no-amp` 可关闭混合精度。CUDA 不可用时默认报错，仅显式 `--allow-cpu` 才允许 CPU 调试，并将设备写入结果。

## 不训练的代码检查

```powershell
& 'C:\Users\Y9000P\anaconda3\envs\pytorch\python.exe' -B -m unittest discover -s tests -v
& 'C:\Users\Y9000P\anaconda3\envs\pytorch\python.exe' run_experiment.py train --help
```

本次检查记录见 [implementation_checks.json](results/implementation_checks.json)。这些检查不能替代一次经你同意的训练 smoke test。

API 和指标参考：[torchvision ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)、
[sklearn AP](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)、
[Willow 作者 AP 源码](https://github.com/vdel/BMVC10/blob/master/src/misc/precisionrecall.m)。
