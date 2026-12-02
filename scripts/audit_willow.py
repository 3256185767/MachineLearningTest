"""Audit the original Willow release without modifying data or training a model."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
from pathlib import Path
import random
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
NAMES = {"InteractingWithComputer": "使用电脑", "Photographing": "拍照",
         "PlayingMusic": "演奏乐器", "RidingBike": "骑行（含摩托车）",
         "RidingHorse": "骑马", "Running": "跑步", "Walking": "走路"}


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def duplicate_groups(mapping):
    groups = defaultdict(list)
    for key, value in mapping.items():
        if value:
            groups[value].append(key)
    return [sorted(v) for v in groups.values() if len(v) > 1]


def crop_box(box, width, height, scale):
    # Original VOC coordinates are 1-based inclusive; Pillow is 0-based half-open.
    x0, y0, x1, y1 = box[0] - 1, box[1] - 1, box[2], box[3]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = (x1 - x0) * scale, (y1 - y0) * scale
    return [max(0, int(np.floor(cx - w / 2))), max(0, int(np.floor(cy - h / 2))),
            min(width, int(np.ceil(cx + w / 2))), min(height, int(np.ceil(cy + h / 2)))]


def audit(data, output, seed):
    output.mkdir(parents=True, exist_ok=True)
    problems = defaultdict(list)
    images, annotations = {}, {}
    for path in sorted((data / "JPEGImages").glob("*.jpg")):
        try:
            with Image.open(path) as im:
                mode = im.mode
                im = im.convert("RGB")
                im.load()
                w, h = im.size
                small = np.asarray(im.convert("L").resize((9, 8)))
                dhash = int("".join("1" if b else "0" for b in
                                   (small[:, 1:] > small[:, :-1]).ravel()), 2)
                images[path.stem] = dict(width=w, height=h, mode=mode,
                    byte_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    pixel_sha256=hashlib.sha256(f"{w},{h}:".encode() + im.tobytes()).hexdigest(),
                    dhash=dhash)
        except Exception as exc:
            problems["unreadable_images"].append(dict(file=path.name, error=str(exc)))
    for path in sorted((data / "Annotations").glob("*.xml")):
        try:
            tree = ET.parse(path).getroot()
            objects = []
            for index, obj in enumerate(tree.findall("object"), 1):
                box = [int(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")]
                objects.append(dict(object_index=index, name=obj.findtext("name"), bbox=box,
                    **{k: int(obj.findtext(k, "0")) for k in ("difficult", "truncated", "occluded")}))
                im = images.get(path.stem)
                if box[2] < box[0] or box[3] < box[1]:
                    problems["invalid_boxes"].append(dict(image=path.stem, index=index, bbox=box))
                elif im and not (1 <= box[0] <= box[2] <= im["width"] and
                                 1 <= box[1] <= box[3] <= im["height"]):
                    problems["out_of_bounds_boxes"].append(dict(image=path.stem, index=index, bbox=box))
            annotations[path.stem] = dict(objects=objects,
                persons=[o for o in objects if o["name"] == "person"], originalfile=tree.findtext("originalfile"),
                flickrid=tree.findtext("source/flickrid"))
            if path.stem in images:
                im = images[path.stem]
                if (int(tree.findtext("size/width")), int(tree.findtext("size/height"))) != (im["width"], im["height"]):
                    problems["size_mismatches"].append(path.stem)
                if tree.findtext("filename") != path.stem + ".jpg":
                    problems["filename_mismatches"].append(path.stem)
        except Exception as exc:
            problems["unreadable_annotations"].append(dict(file=path.name, error=str(exc)))
    problems["images_without_xml"] = sorted(images.keys() - annotations.keys())
    problems["xml_without_images"] = sorted(annotations.keys() - images.keys())
    classes = sorted(NAMES)
    split_rows = {}
    for split in (*SPLITS, "trainval"):
        per_class = {}
        for name in classes:
            records = {}
            for line_number, line in enumerate((data / "ImageSets/Action" / f"{name}_{split}.txt").read_text().splitlines(), 1):
                if not line.strip():
                    continue
                image_id, obj_index, value = line.split()
                key = (image_id, int(obj_index))
                if key in records:
                    problems["duplicate_label_rows"].append([split, name, line_number])
                records[key] = int(value)
                if int(value) not in (-1, 1):
                    problems["unexpected_labels"].append([split, name, line_number, value])
            per_class[name] = records
        reference = set(per_class[classes[0]])
        for name, records in per_class.items():
            if set(records) != reference:
                problems["inconsistent_class_keys"].append([split, name])
        split_rows[split] = per_class
    for name in classes:
        merged = {**split_rows["train"][name], **split_rows["val"][name]}
        if merged != split_rows["trainval"][name]:
            problems["trainval_mismatch"].append(name)

    manifests, stats, image_sets, person_sets = {}, {}, {}, {}
    multi_label, unlabelled = [], []
    for split in SPLITS:
        records = []
        keys = sorted(set().union(*(set(r) for r in split_rows[split].values())))
        for image_id, person_index in keys:
            labels = [name for name in classes if split_rows[split][name].get((image_id, person_index)) == 1]
            if len(labels) > 1:
                multi_label.append(dict(split=split, image_id=image_id, person_index=person_index, labels=labels))
            if not labels:
                unlabelled.append([split, image_id, person_index])
            ann, im = annotations.get(image_id), images.get(image_id)
            if not ann or not im or not 1 <= person_index <= len(ann["persons"]):
                problems["missing_sample_references"].append([split, image_id, person_index])
                continue
            # Official get_DB_images.m counts only objects whose name is 'person'.
            person = ann["persons"][person_index - 1]
            if person["name"] != "person":
                problems["nonperson_samples"].append([split, image_id, person_index])
            records.append(dict(sample_id=f"{image_id}#{person_index}", image_id=image_id,
                image_path=f"JPEGImages/{image_id}.jpg", annotation_path=f"Annotations/{image_id}.xml",
                person_index=person_index, xml_object_index=person["object_index"],
                split=split, width=im["width"], height=im["height"],
                bbox_voc=person["bbox"], crop_xyxy=crop_box(person["bbox"], im["width"], im["height"], 1.0),
                context_crop_xyxy=crop_box(person["bbox"], im["width"], im["height"], 1.5),
                labels=labels, target=[int(c in labels) for c in classes],
                **{k: person[k] for k in ("difficult", "truncated", "occluded")}))
        manifests[split] = records
        image_sets[split] = {k[0] for k in keys}
        person_sets[split] = set(keys)
        stats[split] = dict(images=len(image_sets[split]), persons=len(keys),
            positive_labels=sum(len(r["labels"]) for r in records),
            per_class={c: sum(c in r["labels"] for r in records) for c in classes},
            flags={k: sum(r[k] for r in records) for k in ("difficult", "truncated", "occluded")})
        (output / f"{split}_manifest.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")

    overlaps = {f"{a}__{b}": dict(image_ids=sorted(image_sets[a] & image_sets[b]),
                person_ids=[list(k) for k in sorted(person_sets[a] & person_sets[b])])
                for a, b in itertools.combinations(SPLITS, 2)}
    split_of = {image_id: [s for s in SPLITS if image_id in image_sets[s]] for image_id in images}
    duplicates = {}
    for field in ("byte_sha256", "pixel_sha256", "originalfile", "flickrid"):
        source = images if field in ("byte_sha256", "pixel_sha256") else annotations
        groups = duplicate_groups({k: v[field] for k, v in source.items()})
        duplicates[field] = [dict(image_ids=g, splits=sorted(set(s for k in g for s in split_of.get(k, [])))) for g in groups]
    near = []
    for (a, ia), (b, ib) in itertools.combinations(images.items(), 2):
        distance = (ia["dhash"] ^ ib["dhash"]).bit_count()
        if distance <= 4:
            near.append(dict(image_a=a, image_b=b, dhash_distance=distance,
                             splits_a=split_of[a], splits_b=split_of[b],
                             cross_split=bool(set(split_of[a]) != set(split_of[b]))))
    write_json(output / "near_duplicate_candidates.json", near)
    used = set().union(*image_sets.values())
    summary = dict(dataset="Willow Actions", seed=seed,
        counts=dict(images=len(images), annotations=len(annotations),
                    xml_objects=sum(len(a["objects"]) for a in annotations.values()),
                    xml_persons=sum(len(a["persons"]) for a in annotations.values()),
                    labelled_persons=sum(s["persons"] for s in stats.values())),
        person_index_rule="1-based ordinal among person objects only, as in official get_DB_images.m",
        samples_with_different_person_and_object_index=sum(r["person_index"] != r["xml_object_index"]
            for records in manifests.values() for r in records),
        classes=classes, splits=stats, overlaps=overlaps, duplicate_groups=duplicates,
        near_duplicates=dict(method="64-bit dHash, Hamming distance <= 4; candidates only, not proof", count=len(near),
                             cross_split_count=sum(p["cross_split"] for p in near)),
        multi_label_samples=multi_label, unlabelled_samples=unlabelled,
        unused_images=sorted(images.keys() - used), image_modes=dict(Counter(i["mode"] for i in images.values())),
        issues={k: v for k, v in problems.items() if v},
        input_manifest_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((data / "ImageSets/Action").glob("*.txt"))})
    write_json(output / "audit_summary.json", summary)
    write_json(output / "class_names.json", classes)
    with (output / "class_counts.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "中文", *SPLITS])
        for c in classes:
            writer.writerow([c, NAMES[c], *(stats[s]["per_class"][c] for s in SPLITS)])
    plot_counts(output, classes, stats)
    plot_samples(data, output, classes, manifests["train"], seed)
    if near:
        plot_near(data, output, near)
    write_report(output, summary)
    print(json.dumps({k: summary[k] for k in ("counts", "splits", "issues", "near_duplicates",
        "samples_with_different_person_and_object_index")}, ensure_ascii=False, indent=2))


def plot_counts(output, classes, stats):
    fig, ax = plt.subplots(figsize=(11, 5.5), layout="constrained")
    x = np.arange(len(classes))
    for offset, split, color in zip((-0.25, 0, 0.25), SPLITS, ("#9ca3af", "#475569", "#2563eb")):
        bars = ax.bar(x + offset, [stats[split]["per_class"][c] for c in classes], .24, label=split, color=color)
        ax.bar_label(bars, fontsize=8, padding=3)
    ax.set_xticks(x, ["Computer", "Photo", "Music", "Bike", "Horse", "Running", "Walking"])
    ax.set(xlabel="Action class", ylabel="Positive person labels (count)",
           title="Willow Actions: official split class counts")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(.02, .005, "Source: downloaded official annotations. Test includes one person with two positive labels.", fontsize=8)
    fig.savefig(output / "class_distribution.png", dpi=160)
    plt.close(fig)


def plot_samples(data, output, classes, records, seed):
    rng = random.Random(seed)
    fig, axes = plt.subplots(len(classes), 3, figsize=(12, 20), layout="constrained")
    selected = []
    for row, name in enumerate(classes):
        candidates = [r for r in records if name in r["labels"]]
        if not candidates:
            raise ValueError(f"No training examples for {name}")
        sample = rng.choice(candidates)
        selected.append(sample["sample_id"])
        with Image.open(data / sample["image_path"]) as im:
            im = im.convert("RGB")
            x0, y0, x1, y1 = sample["crop_xyxy"]
            axes[row, 0].imshow(im)
            axes[row, 0].add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, edgecolor="#ef4444", linewidth=2))
            axes[row, 1].imshow(im.crop(sample["crop_xyxy"]))
            axes[row, 2].imshow(im.crop(sample["context_crop_xyxy"]))
        axes[row, 0].set_title(f"{name}\n{sample['sample_id']} | train", fontsize=10)
        axes[row, 1].set_title("Person box (1.0x)", fontsize=10)
        axes[row, 2].set_title("Person + context (1.5x)", fontsize=10)
        for ax in axes[row]:
            ax.axis("off")
    fig.suptitle(f"Willow training samples | seed {seed}\nRed box = target person; crops clipped to image boundaries", fontsize=15)
    fig.savefig(output / "training_samples.png", dpi=130)
    plt.close(fig)
    write_json(output / "preview_samples.json", selected)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), layout="constrained")
    by_id = {r["sample_id"]: r for r in records}
    for ax, sample_id in zip(axes.ravel(), selected):
        sample = by_id[sample_id]
        with Image.open(data / sample["image_path"]) as im:
            ax.imshow(im)
        x0, y0, x1, y1 = sample["crop_xyxy"]
        ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, edgecolor="#ef4444", linewidth=2))
        ax.set_title(f"{sample['labels'][0]}\n{sample_id} | train", fontsize=10)
        ax.axis("off")
    fig.delaxes(axes.ravel()[-1])
    fig.suptitle(f"Willow Actions: one training example per class (seed {seed})\nRed box marks the target person", fontsize=14)
    fig.savefig(output / "training_samples_compact.png", dpi=130)
    plt.close(fig)


def plot_near(data, output, pairs):
    chosen = sorted(pairs, key=lambda p: (not p["cross_split"], p["dhash_distance"]))[:12]
    fig, axes = plt.subplots(len(chosen), 2, figsize=(10, 3 * len(chosen)), squeeze=False, layout="constrained")
    for row, pair in enumerate(chosen):
        for col, suffix in enumerate(("a", "b")):
            image_id = pair[f"image_{suffix}"]
            with Image.open(data / "JPEGImages" / f"{image_id}.jpg") as im:
                axes[row, col].imshow(im)
            axes[row, col].set_title(f"{image_id} | {','.join(pair[f'splits_{suffix}'])} | dHash distance {pair['dhash_distance']}", fontsize=10)
            axes[row, col].axis("off")
    fig.suptitle("Potential near duplicates: visual review only (not model evaluation)")
    fig.savefig(output / "near_duplicate_review.png", dpi=110)
    plt.close(fig)


def write_report(output, summary):
    lines = ["# Willow Actions 数据核验与读取方案", "",
        "统计来自本目录 audit_summary.json；本次仅审计数据、生成清单与样本图，未训练或评估模型。", "",
        "## 1. 数据规模与版本", "",
        f"当前官方包包含 {summary['counts']['images']} 张图片、{summary['counts']['annotations']} 个 XML；"
        f"XML 中共 {summary['counts']['xml_persons']} 个人物框，动作划分实际引用 {summary['counts']['labelled_persons']} 个人物。",
        "其余人物框不能擅自当作有标签训练样本。",
        "官网简介仍写 968 张；作者修正版论文明确写 911 张，并说明结果与修正数据版本一致，因此当前包的规模有论文依据。", "",
        "## 2. 官方划分与类别", ""]
    for split, s in summary["splits"].items():
        lines.append(f"- {split}：{s['images']} 张图片，{s['persons']} 个人物样本，{s['positive_labels']} 个正标签。")
    lines += ["", "训练集每类 40 个，验证集每类 30 个；测试集不均衡。trainval 文件与 train、val 合并结果一致。",
        "每类数量详见 class_counts.csv。正标签数不一定等于独立人物数。", "",
        "![图1：各划分的正标签数量](class_distribution.png)", "",
        "## 3. 完整性与泄漏检查", "",
        f"结构异常项：{len(summary['issues'])} 类。详细明细以 audit_summary.json 的 issues 为准。",
        "已检查图片解码、XML 尺寸与文件名、边界框合法性、人物索引、类别文件样本集合一致性、标签取值、重复行和 trainval 合并一致性。",
        "train、val、test 的图片 ID 和人物 ID 两两无交叉；911 张图片全部用于官方划分。",
        "文件 SHA-256、解码 RGB 像素 SHA-256、原始文件名及 Flickr ID 均未发现重复组。",
        f"64 位 dHash 汉明距离 ≤4 的近重复候选共 {summary['near_duplicates']['count']} 对。"
        "该启发式检查无法排除所有裁剪、变形或同场景连拍，不能据此承诺绝无泄漏。", "",
        "## 4. 两项必须正确处理的标签规则", "",
        "标签文件每行是 image_id、person_index、二元标签（1 或 -1）。person_index 从 1 开始，"
        "只在 XML 中 name=person 的对象里计数，并非所有 object 的编号。动作类别取自 ImageSets/Action，不能从 XML 的 name 读取。",
        f"本包有 {summary['samples_with_different_person_and_object_index']} 个样本的人物编号与全体对象编号不同。"
        "已按作者 get_DB_images.m 的人物筛选规则生成清单，并同时保存 person_index 和 xml_object_index 便于检查。",
        "例如 action0222 的第 1 个 object 是 bicycle，第 2 个 object 才是第 1 个人物。",
        "测试集 action0934#1 同时标记 Photographing 与 Walking；保留两项，不删除、不任意挑选一个标签。",
        "训练与验证样本均为单标签；测试为 632 个人物、633 个正标签。RidingBike 的样本也含摩托车骑行，展示时称为骑行，保留原类别名。", "",
        "## 5. 基线读取方案（待后续实现训练代码）", "",
        "- 一行 JSONL 表示一个目标人物；图片路径相对于 dataset/Willow_Actions/willowactions。",
        "- 类别顺序固定为 class_names.json；target 为七维 0/1 向量，保留多标签。",
        "- 原始边界框保存于 bbox_voc（1-based、两端包含）；crop_xyxy 为 Pillow 使用的 0-based、右下端不包含坐标。",
        "- 建议默认采用人物框宽高各扩大 1.5 倍的 context_crop_xyxy，保留动作相关物体；1.0 倍人物框和整图留作后续对照。"
        "扩大后的坐标向外取整并裁到图像边界，这一取整约定记录在脚本中。",
        "- 进入网络前建议等比例缩放并补边到 224×224，避免中心裁剪切掉目标。训练增强只用于 train。",
        "- 建议 ResNet18 输出七个 logits，BCEWithLogitsLoss + sigmoid；主指标使用每类 AP 与 mAP，补充 micro/macro F1。"
        "阈值固定或只用验证集选择；测试集只在方案锁定后评估。",
        "- 若与作者数值比较，单列作者 precisionrecall.m 的 11 点插值 AP/mAP；现代非插值 AP 必须另命名，不能混报。"
        "作者 Accuracy 是类别平均准确率，也不能直接等同普通 overall accuracy。",
        "- 常规单标签 Accuracy、Macro-F1 和混淆矩阵如需提供，单独限定单标签子集并注明样本数；"
        "完整测试集的多标签评估仍须保留全部 632 人。",
        "- 保留官方 train/val/test，不把 trainval 额外加入 train。保留 difficult/truncated/occluded 标记，不自动删除难样本。",
        "- 此方案使用已标注的目标人物框。将来独立图片预测需要指定人物框，或另加人物检测流程；不能把框内分类成绩当作端到端检测成绩。", "",
        "## 6. 样本图", "",
        "以下只抽取训练集，每类固定种子随机选取 1 个人物。红框对应目标人物。未生成测试预测或误分类图。", "",
        "![图2：训练样本与目标人物](training_samples_compact.png)", "",
        "![图3：原图、人物框、扩大人物框对比](training_samples.png)", "",
        "## 7. 可追溯资料", "",
        "- [官方数据集页面](https://www.di.ens.fr/willow/research/stillactions/)",
        "- [作者修正版论文](https://www.di.ens.fr/willow/research/stillactions/delaitre_BMVC10.pdf)",
        "- [官方人物索引解析](https://github.com/vdel/BMVC10/blob/master/src/misc/get_DB_images.m)",
        "- [官方 AP 计算](https://github.com/vdel/BMVC10/blob/master/src/misc/precisionrecall.m)",
        "- 本地 reference/ 保留本次只读查阅的四个 MATLAB 源文件，未执行它们。", ""]
    (output / "audit_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "dataset/Willow_Actions/willowactions")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/willow_audit")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    audit(args.data_root.resolve(), args.output_dir.resolve(), args.seed)
