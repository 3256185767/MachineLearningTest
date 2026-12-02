import argparse
import os
import shutil
import tempfile

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.models.detection import keypointrcnn_resnet50_fpn, KeypointRCNN_ResNet50_FPN_Weights


# COCO-17：0 鼻子，1/2 眼，3/4 耳，5/6 肩，7/8 肘，9/10 腕，11/12 髋，13/14 膝，15/16 踝。
# 左右是人自己的左右。
KEYPOINT_NAMES = [
    '鼻子', '左眼', '右眼', '左耳', '右耳',
    '左肩', '右肩', '左肘', '右肘', '左腕', '右腕',
    '左髋', '右髋', '左膝', '右膝', '左踝', '右踝',
]
SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]
LEFT_INDEXES = {1, 3, 5, 7, 9, 11, 13, 15}
RIGHT_INDEXES = {2, 4, 6, 8, 10, 12, 14, 16}
VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.m4v'}


def keypoint_color(index):
    if index in LEFT_INDEXES:
        return (31, 119, 180)
    if index in RIGHT_INDEXES:
        return (255, 127, 14)
    return (44, 160, 44)


WEIGHTS_URL = 'https://download.pytorch.org/models/keypointrcnn_resnet50_fpn_coco-fc266e95.pth'


def default_weights_path():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_dir, 'weights', 'keypointrcnn_resnet50_fpn_coco-fc266e95.pth')


def load_model(device, box_score_threshold, weights_path):
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f'找不到权重: {weights_path}\n'
            f'请自行下载后放到该路径:\n{WEIGHTS_URL}'
        )
    # weights 和 weights_backbone 都设为空，避免 torchvision 再去网上拉文件。
    model = keypointrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        box_score_thresh=box_score_threshold,
    )
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, KeypointRCNN_ResNet50_FPN_Weights.COCO_V1.transforms()


def detect_poses(model, transform, image, device):
    tensor = transform(image).to(device)
    with torch.no_grad():
        prediction = model([tensor])[0]
    return {key: value.detach().cpu() for key, value in prediction.items()}


def box_area(box):
    width = max(0.0, float(box[2] - box[0]))
    height = max(0.0, float(box[3] - box[1]))
    return width * height


def intersection_area(first, second):
    x1 = max(float(first[0]), float(second[0]))
    y1 = max(float(first[1]), float(second[1]))
    x2 = min(float(first[2]), float(second[2]))
    y2 = min(float(first[3]), float(second[3]))
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def suppress_overlaps(prediction, overlap_threshold):
    """小框大部分落在大框里时，只保留置信度更高的那一个。"""
    boxes = prediction['boxes']
    scores = prediction['scores']
    if len(scores) <= 1:
        return prediction, 0
    order = torch.argsort(scores, descending=True)
    kept = []
    for index in order.tolist():
        area = box_area(boxes[index])
        if area <= 0:
            continue
        covered = False
        for kept_index in kept:
            overlap = intersection_area(boxes[index], boxes[kept_index])
            smaller = min(area, box_area(boxes[kept_index]))
            if smaller > 0 and overlap / smaller >= overlap_threshold:
                covered = True
                break
        if not covered:
            kept.append(index)
    kept_index = torch.tensor(kept, dtype=torch.long)
    filtered = {key: value[kept_index] for key, value in prediction.items()}
    return filtered, len(scores) - len(kept)


def draw_poses(image, prediction, keypoint_threshold):
    canvas = image.convert('RGB')
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    line_width = max(2, int(round(min(width, height) / 180)))
    radius = max(3, line_width + 1)

    keypoints = prediction['keypoints']
    keypoint_scores = prediction['keypoints_scores']
    boxes = prediction['boxes']
    scores = prediction['scores']

    for person_keypoints, person_scores, box, score in zip(keypoints, keypoint_scores, boxes, scores):
        visible = person_scores >= keypoint_threshold
        for start, end in SKELETON:
            if not (bool(visible[start]) and bool(visible[end])):
                continue
            x1, y1 = person_keypoints[start, :2].tolist()
            x2, y2 = person_keypoints[end, :2].tolist()
            draw.line([(x1, y1), (x2, y2)], fill=keypoint_color(start), width=line_width)
        for index in range(person_keypoints.shape[0]):
            if not bool(visible[index]):
                continue
            x, y = person_keypoints[index, :2].tolist()
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill=keypoint_color(index),
                outline=(255, 255, 255),
            )
        x1, y1, x2, y2 = box.tolist()
        draw.rectangle((x1, y1, x2, y2), outline=(80, 80, 80), width=max(1, line_width - 1))
        draw.text((x1, max(0, y1 - 14)), f'{float(score):.2f}', fill=(80, 80, 80))
    return canvas


def is_video(path):
    return os.path.splitext(path)[1].lower() in VIDEO_EXTENSIONS


def annotate(model, transform, image, device, keypoint_threshold, overlap_threshold):
    prediction = detect_poses(model, transform, image, device)
    prediction, removed = suppress_overlaps(prediction, overlap_threshold)
    canvas = draw_poses(image, prediction, keypoint_threshold)
    return canvas, prediction, removed


def open_video(path):
    """OpenCV 在 Windows 上打不开中文路径，打不开时复制到临时英文路径。"""
    capture = cv2.VideoCapture(path)
    if capture.isOpened():
        return capture, None
    temp = tempfile.NamedTemporaryFile(suffix=os.path.splitext(path)[1] or '.mp4', delete=False)
    temp.close()
    shutil.copyfile(path, temp.name)
    capture = cv2.VideoCapture(temp.name)
    if not capture.isOpened():
        os.remove(temp.name)
        raise RuntimeError(f'无法打开视频: {path}')
    return capture, temp.name


def process_video(model, transform, video_path, output_path, device, keypoint_threshold, overlap_threshold):
    capture, temp_source = open_video(video_path)
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    temp_output = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
    temp_output.close()
    writer = cv2.VideoWriter(
        temp_output.name,
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f'无法写入视频: {output_path}')

    total_text = str(frame_count) if frame_count > 0 else '?'
    print(f'视频 {width}×{height}，{fps:.2f} 帧/秒，共 {total_text} 帧。处理完再保存，不实时显示。')
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            canvas, prediction, removed = annotate(
                model, transform, image, device, keypoint_threshold, overlap_threshold
            )
            writer.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
            index += 1
            if index == 1 or index % 20 == 0 or index == frame_count:
                print(f'已处理 {index}/{total_text} 帧，本帧 {len(prediction["scores"])} 人，去掉重叠 {removed} 个')
    finally:
        capture.release()
        writer.release()
        if temp_source and os.path.isfile(temp_source):
            os.remove(temp_source)
    if index == 0:
        os.remove(temp_output.name)
        raise RuntimeError(f'视频没有可读的帧: {video_path}')
    shutil.copyfile(temp_output.name, output_path)
    os.remove(temp_output.name)
    print(f'已保存视频: {output_path}')


def print_poses(prediction, keypoint_threshold):
    scores = prediction['scores']
    keypoint_scores = prediction['keypoints_scores']
    print(f'检测到 {len(scores)} 个人')
    for person_index, (score, point_scores) in enumerate(zip(scores, keypoint_scores), start=1):
        visible = [KEYPOINT_NAMES[index] for index, point_score in enumerate(point_scores) if point_score >= keypoint_threshold]
        print(f'  人物 {person_index}: 置信度 {float(score):.2f}，可见关键点 {len(visible)}/17')
        if visible:
            print('    ' + '、'.join(visible))


def parse_args():
    parser = argparse.ArgumentParser(description='用 COCO-17 预训练模型识别图像或视频中的人体姿态')
    parser.add_argument('input', help='输入图像或视频路径')
    parser.add_argument('--weights', default=default_weights_path(), help='本地 COCO 预训练权重路径')
    parser.add_argument('--output', default='', help='结果路径，默认保存在 results 目录')
    parser.add_argument('--box-threshold', type=float, default=0.7, help='人体框置信度阈值')
    parser.add_argument('--keypoint-threshold', type=float, default=0.5, help='关键点置信度阈值')
    parser.add_argument('--overlap-threshold', type=float, default=0.5, help='小框被另一框盖住的比例达到该值时视为同一个人')
    return parser.parse_args()


def main():
    args = parse_args()
    input_path = os.path.abspath(args.input)
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f'找不到输入文件: {input_path}')

    video = is_video(input_path)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    name = os.path.splitext(os.path.basename(input_path))[0]
    if args.output:
        output_path = os.path.abspath(args.output)
    elif video:
        output_path = os.path.join(base_dir, 'results', f'{name}_pose.mp4')
    else:
        output_path = os.path.join(base_dir, 'results', f'{name}_pose.png')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device)
    model, transform = load_model(device, args.box_threshold, os.path.abspath(args.weights))
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    if video:
        process_video(
            model, transform, input_path, output_path, device,
            args.keypoint_threshold, args.overlap_threshold,
        )
        return

    image = Image.open(input_path)
    canvas, prediction, removed = annotate(
        model, transform, image, device, args.keypoint_threshold, args.overlap_threshold,
    )
    if removed:
        print(f'去掉 {removed} 个重叠检测')
    print_poses(prediction, args.keypoint_threshold)
    canvas.save(output_path)
    print(f'已保存图像: {output_path}')


if __name__ == '__main__':
    main()
