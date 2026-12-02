# Willow Actions 数据核验与读取方案

统计来自本目录 audit_summary.json；本次仅审计数据、生成清单与样本图，未训练或评估模型。

## 1. 数据规模与版本

当前官方包包含 911 张图片、911 个 XML；XML 中共 1499 个人物框，动作划分实际引用 1122 个人物。
其余人物框不能擅自当作有标签训练样本。
官网简介仍写 968 张；作者修正版论文明确写 911 张，并说明结果与修正数据版本一致，因此当前包的规模有论文依据。

## 2. 官方划分与类别

- train：241 张图片，280 个人物样本，280 个正标签。
- val：186 张图片，210 个人物样本，210 个正标签。
- test：484 张图片，632 个人物样本，633 个正标签。

训练集每类 40 个，验证集每类 30 个；测试集不均衡。trainval 文件与 train、val 合并结果一致。
每类数量详见 class_counts.csv。正标签数不一定等于独立人物数。

![图1：各划分的正标签数量](class_distribution.png)

## 3. 完整性与泄漏检查

结构异常项：0 类。详细明细以 audit_summary.json 的 issues 为准。
已检查图片解码、XML 尺寸与文件名、边界框合法性、人物索引、类别文件样本集合一致性、标签取值、重复行和 trainval 合并一致性。
train、val、test 的图片 ID 和人物 ID 两两无交叉；911 张图片全部用于官方划分。
文件 SHA-256、解码 RGB 像素 SHA-256、原始文件名及 Flickr ID 均未发现重复组。
64 位 dHash 汉明距离 ≤4 的近重复候选共 0 对。该启发式检查无法排除所有裁剪、变形或同场景连拍，不能据此承诺绝无泄漏。

## 4. 两项必须正确处理的标签规则

标签文件每行是 image_id、person_index、二元标签（1 或 -1）。person_index 从 1 开始，只在 XML 中 name=person 的对象里计数，并非所有 object 的编号。动作类别取自 ImageSets/Action，不能从 XML 的 name 读取。
本包有 163 个样本的人物编号与全体对象编号不同。已按作者 get_DB_images.m 的人物筛选规则生成清单，并同时保存 person_index 和 xml_object_index 便于检查。
例如 action0222 的第 1 个 object 是 bicycle，第 2 个 object 才是第 1 个人物。
测试集 action0934#1 同时标记 Photographing 与 Walking；保留两项，不删除、不任意挑选一个标签。
训练与验证样本均为单标签；测试为 632 个人物、633 个正标签。RidingBike 的样本也含摩托车骑行，展示时称为骑行，保留原类别名。

## 5. 基线读取方案（待后续实现训练代码）

- 一行 JSONL 表示一个目标人物；图片路径相对于 dataset/Willow_Actions/willowactions。
- 类别顺序固定为 class_names.json；target 为七维 0/1 向量，保留多标签。
- 原始边界框保存于 bbox_voc（1-based、两端包含）；crop_xyxy 为 Pillow 使用的 0-based、右下端不包含坐标。
- 建议默认采用人物框宽高各扩大 1.5 倍的 context_crop_xyxy，保留动作相关物体；1.0 倍人物框和整图留作后续对照。扩大后的坐标向外取整并裁到图像边界，这一取整约定记录在脚本中。
- 进入网络前建议等比例缩放并补边到 224×224，避免中心裁剪切掉目标。训练增强只用于 train。
- 建议 ResNet18 输出七个 logits，BCEWithLogitsLoss + sigmoid；主指标使用每类 AP 与 mAP，补充 micro/macro F1。阈值固定或只用验证集选择；测试集只在方案锁定后评估。
- 若与作者数值比较，单列作者 precisionrecall.m 的 11 点插值 AP/mAP；现代非插值 AP 必须另命名，不能混报。作者 Accuracy 是类别平均准确率，也不能直接等同普通 overall accuracy。
- 常规单标签 Accuracy、Macro-F1 和混淆矩阵如需提供，单独限定单标签子集并注明样本数；完整测试集的多标签评估仍须保留全部 632 人。
- 保留官方 train/val/test，不把 trainval 额外加入 train。保留 difficult/truncated/occluded 标记，不自动删除难样本。
- 此方案使用已标注的目标人物框。将来独立图片预测需要指定人物框，或另加人物检测流程；不能把框内分类成绩当作端到端检测成绩。

## 6. 样本图

以下只抽取训练集，每类固定种子随机选取 1 个人物。红框对应目标人物。未生成测试预测或误分类图。

![图2：训练样本与目标人物](training_samples_compact.png)

![图3：原图、人物框、扩大人物框对比](training_samples.png)

## 7. 可追溯资料

- [官方数据集页面](https://www.di.ens.fr/willow/research/stillactions/)
- [作者修正版论文](https://www.di.ens.fr/willow/research/stillactions/delaitre_BMVC10.pdf)
- [官方人物索引解析](https://github.com/vdel/BMVC10/blob/master/src/misc/get_DB_images.m)
- [官方 AP 计算](https://github.com/vdel/BMVC10/blob/master/src/misc/precisionrecall.m)
- 本地 reference/ 保留本次只读查阅的四个 MATLAB 源文件，未执行它们。
