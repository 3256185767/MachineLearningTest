"""Sequential video inference for the manually launched motion demo."""
from collections import deque
from dataclasses import dataclass
import hashlib
import importlib
from io import BytesIO
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from motion_prediction.forecast import PoseGRU
from motion_prediction.forecast_data import WindowSpec, _anchor_scale
from motion_prediction.joints import COCO_COMMON_TO_PENN, COMMON_JOINTS
from motion_prediction.predict_video import SKELETON12, draw_skeleton
from motion_prediction.tracking import SinglePersonTracker

ROOT = Path(__file__).resolve().parents[1]


def load_video_forecaster(checkpoint, device):
    """Load a GRU with the input protocol of its training dataset."""
    data = Path(checkpoint).read_bytes()
    saved = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
    dataset = saved.get("training_dataset", "penn_action")
    if dataset not in ("penn_action", "ntu120") or saved.get("model_name", "gru") != "gru":
        raise ValueError("当前窗口支持 Penn Action 和 NTU 120 的 GRU 检查点")
    results = ROOT / "results/motion_prediction"
    split_path = results / ("ntu120/split.json" if dataset == "ntu120" else "split_seed42.json")
    split_data = split_path.read_bytes()
    split = json.loads(split_data)
    if saved["split_sha256"] != hashlib.sha256(split_data).hexdigest():
        raise ValueError(f"检查点与 {split_path.name} 的数据划分不匹配")
    if dataset == "ntu120":
        spec = WindowSpec(**saved["window_spec"])
        if (saved.get("joint_order") != "penn" or saved.get("archive_sha256") != split["archive_sha256"]
                or (spec.history, spec.future) != (split["history"], split["future"])):
            raise ValueError("NTU 检查点的数据来源、关节顺序或预测帧数不匹配")
    else:
        spec = WindowSpec(**split["window_spec"])
        if tuple(split["joint_order"]) != COMMON_JOINTS:
            raise ValueError("Penn Action 检查点的关节顺序不匹配")
    spec.validate()
    if saved["future"] != spec.future:
        raise ValueError("检查点的未来帧数不匹配")
    model = PoseGRU(spec.future, saved["hidden"])
    model.load_state_dict(saved["model"])
    return model.to(device).eval(), spec, dataset, hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class LivePrediction:
    keypoints: np.ndarray
    valid: np.ndarray
    method: str
    origin: int  # Zero-based index of the last observation used.
    track_id: int

    def remaining(self, frame_index):
        """Row zero of the returned array always predicts frame_index + 1."""
        return self.keypoints[frame_index - self.origin:]


class LivePoseForecaster:
    """Maintain observed history separately from already issued predictions."""

    def __init__(self, model, spec, device):
        self.model = model
        self.spec = spec
        self.device = device
        self.history = deque(maxlen=spec.history)
        self.reset()

    def reset(self):
        self.history.clear()
        self.track_id = None
        self.last_gru = None

    def update(self, frame_index, choice, points, valid):
        if choice.index is None:
            self.history.clear()
            self.track_id = None
            if choice.reason != "no_detection":
                self.last_gru = None
            reason = "当前帧未检出人物" if choice.reason == "no_detection" else "人物关联不确定"
        else:
            if self.track_id != choice.track_id:
                self.reset()
                self.track_id = choice.track_id
            self.history.append((points, valid))
            reason = f"收集同一人物的历史 {len(self.history)}/{self.spec.history} 帧"
            if len(self.history) == self.spec.history:
                prediction, reason = self._predict_gru(frame_index)
                if prediction is not None:
                    self.last_gru = prediction
                    return prediction, reason

        if self.last_gru is not None:
            remaining = len(self.last_gru.remaining(frame_index))
            if remaining:
                origin = self.last_gru.origin + 1
                return self.last_gru, f"{reason}。沿用第 {origin} 帧的 GRU 预测，还可查看未来 {remaining} 帧"
            # Only a previously forecast, still-observed track can use persistence.
            # Every displayed joint in this baseline must come from this very frame.
            if self.track_id == self.last_gru.track_id and any(valid[a] and valid[b] for a, b in SKELETON12):
                pose = np.where(valid[:, None], points, 0)
                held = np.broadcast_to(pose, (self.spec.future, *pose.shape))
                return (LivePrediction(held, valid, "last_pose", frame_index, choice.track_id),
                        f"{reason}。临时使用姿态保持，显示当前可见的 {int(valid.sum())} 个关节")
            if self.track_id is None:
                self.last_gru = None
        return None, reason

    @torch.inference_mode()
    def _predict_gru(self, frame_index):
        points = np.stack([xy for xy, _ in self.history])
        masks = np.stack([mask for _, mask in self.history])
        counts = masks.sum(axis=1)
        if counts[-1] < self.spec.min_visible:
            return None, "当前帧有效关节不足"
        norm = _anchor_scale(points, masks, -1)
        if norm is None:
            return None, "当前帧双髋不可见或身体尺度不足"
        # Live inference can tolerate a few sparse observations on a continuous
        # track. Keep their real masks and require a reliable current anchor.
        sparse = int(np.count_nonzero(counts[:-1] < self.spec.min_visible))
        if sparse > self.spec.history // 5 or (counts == 0).any():
            return None, "历史中可用关节过少"
        anchor, scale = norm
        xy = (points - anchor) / scale
        xy[~masks] = 0
        features = np.concatenate((xy, masks[..., None].astype(np.float32)), axis=2)
        inputs = torch.from_numpy(features[None]).to(self.device, non_blocking=True)
        forecast = self.model(inputs)[0].cpu().numpy() * scale + anchor
        if not np.isfinite(forecast).all():
            raise RuntimeError("模型返回了非有限坐标")
        method = "gru_masked_history" if sparse else "gru"
        reason = f"GRU 已更新 · {sparse} 帧历史关节不全" if sparse else "GRU 预测就绪"
        return LivePrediction(forecast, np.ones(12, bool), method, frame_index, self.track_id), reason


class MotionPreviewEngine:
    def __init__(self, checkpoint, allow_cpu=False):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type != "cuda" and not allow_cpu:
            raise RuntimeError("CUDA 不可用；仅调试时可使用 --allow-cpu")
        self.load_forecaster(checkpoint)
        self.pose = importlib.import_module("姿态识别.main")
        self.detector, self.transform = self.pose.load_model(self.device, .7, self.pose.default_weights_path())
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
        self.capture = None
        self.temp_source = None
        self.tracker = SinglePersonTracker()

    def load_forecaster(self, checkpoint):
        path = Path(checkpoint).resolve()
        model, spec, dataset, digest = load_video_forecaster(path, self.device)
        self.checkpoint = str(path)
        self.checkpoint_sha256 = digest
        self.training_dataset = dataset
        self.spec = spec
        self.live = LivePoseForecaster(model, spec, self.device)

    def open(self, path):
        self.close()
        self.capture, self.temp_source = self.pose.open_video(str(path))
        self.source = str(Path(path).resolve())
        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS))
        self.total = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(self.fps) or self.fps <= 0:
            self.close()
            raise ValueError("无法读取视频帧率")
        self.index = 0
        self.tracker = SinglePersonTracker()
        return {"frames": self.total, "fps": self.fps}

    def close(self):
        self.live.reset()
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        if self.temp_source:
            Path(self.temp_source).unlink(missing_ok=True)
            self.temp_source = None

    def step(self):
        if self.capture is None:
            return None
        ok, frame = self.capture.read()
        if not ok:
            self.close()
            return None
        height, width = frame.shape[:2]
        rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        detection = self.pose.detect_poses(self.detector, self.transform, rgb, self.device)
        detection, _ = self.pose.suppress_overlaps(detection, .8)
        keep = detection["scores"].numpy() >= .7
        boxes = detection["boxes"].numpy()[keep]
        all_points = detection["keypoints"].numpy()[keep, :, :2]
        all_scores = detection["keypoints_scores"].numpy()[keep]
        all_valid = (all_scores >= .5) & np.isfinite(all_points).all(axis=2)
        all_valid &= (all_points[:, :, 0] >= 0) & (all_points[:, :, 0] < width)
        all_valid &= (all_points[:, :, 1] >= 0) & (all_points[:, :, 1] < height)
        choice = self.tracker.choose(boxes, all_points, all_valid)
        if choice.index is None:
            points, valid = np.zeros((12, 2), np.float32), np.zeros(12, bool)
        else:
            points = all_points[choice.index, 5:17][list(COCO_COMMON_TO_PENN)].copy()
            valid = all_valid[choice.index, 5:17][list(COCO_COMMON_TO_PENN)].copy()
        forecast, reason = self.live.update(self.index, choice, points, valid)
        predicted = forecast.remaining(self.index) if forecast is not None else None
        result = {"source": self.source, "checkpoint": self.checkpoint, "checkpoint_sha256": self.checkpoint_sha256,
                  "training_dataset": self.training_dataset, "device": str(self.device),
                  "frame_index": self.index, "video_frames": self.total, "fps": self.fps,
                  "timestamp_s": self.index / self.fps, "track_id": choice.track_id,
                  "history_frames": len(self.live.history), "history_required": self.spec.history,
                  "future_frames": self.spec.future, "valid_joints": int(valid.sum()), "status": reason,
                  "current_keypoints": [xy.tolist() if good else None for xy, good in zip(points, valid)],
                  "forecast_keypoints": predicted.tolist() if predicted is not None else None,
                  "forecast_method": forecast.method if forecast else None,
                  "forecast_origin_frame_index": forecast.origin if forecast else None,
                  "forecast_track_id": forecast.track_id if forecast else None,
                  "forecast_valid": forecast.valid.tolist() if forecast else None,
                  "joint_order": COMMON_JOINTS, "coco_common12_to_penn_indices": COCO_COMMON_TO_PENN,
                  "coordinate_unit": "source video pixels", "width": width, "height": height,
                  "note": "未来预测叠加在当前背景上；不是未来实拍画面。模型按帧预测，不假设跨视频时间尺度相同。"}
        self.index += 1
        return rgb, result


def display_horizon(result, requested):
    predicted = result["forecast_keypoints"]
    return min(max(int(requested), 1), len(predicted)) if predicted is not None and len(predicted) else None


def render_overlay(frame, result, horizon):
    canvas = cv2.cvtColor(np.asarray(frame.convert("RGB")), cv2.COLOR_RGB2BGR).copy()
    current = result["current_keypoints"]
    valid = np.array([xy is not None for xy in current])
    points = np.array([xy if xy is not None else [0, 0] for xy in current], dtype=np.float32)
    held = result.get("forecast_method") == "last_pose"
    draw_skeleton(canvas, points, valid, (0, 210, 0), 4 if held else 2)
    horizon = display_horizon(result, horizon)
    if horizon is not None:
        prediction = np.asarray(result["forecast_keypoints"][horizon - 1])
        mask = np.asarray(result.get("forecast_valid", np.ones(12, bool)), dtype=bool)
        draw_skeleton(canvas, prediction, mask, (0, 150, 255) if held else (255, 0, 255))
    return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
