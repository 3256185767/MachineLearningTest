"""Local inference and camera capture for the desktop demo (no training)."""
import math
import threading
import time

from PIL import Image
import torch

from .dataset import build_transform, person_crop_box
from .models import load_checkpoint
from .runtime import select_device

LABELS = {"InteractingWithComputer": "使用电脑", "Photographing": "拍照",
          "PlayingMusic": "演奏乐器", "RidingBike": "骑行", "RidingHorse": "骑马",
          "Running": "跑步", "Walking": "走路"}


def roi_to_voc(roi, size):
    if roi is None:
        return None
    w, h = size
    x0, y0, x1, y1 = roi
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("请拖出有效的人物区域")
    return [min(w, math.floor(x0*w)+1), min(h, math.floor(y0*h)+1),
            min(w, math.ceil(x1*w)), min(h, math.ceil(y1*h))]


class Predictor:
    def __init__(self, checkpoint, allow_cpu=False):
        self.device = select_device(allow_cpu)
        self.model, info = load_checkpoint(checkpoint, self.device)
        self.config, self.classes = info["config"], info["classes"]
        self.checkpoint = str(checkpoint)
        self.transform = build_transform(self.config["image_size"])

    def infer(self, image, roi=None, whole_image=False):
        image = image.convert("RGB")
        box = roi_to_voc(roi, image.size)
        region = image
        if self.config["view"] == "person":
            if box is None and not whole_image:
                raise ValueError("请先拖框选择目标人物，或勾选整图识别")
            if box:
                region = image.crop(person_crop_box(box, *image.size, self.config["crop_scale"]))
        elif box:
            raise ValueError("当前检查点按整图训练，请清除人物框并使用整图")
        tensor = self.transform(region).unsqueeze(0).to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode(), torch.amp.autocast(device_type=self.device.type,
                enabled=self.config["amp_enabled"] and self.device.type == "cuda"):
            values = self.model(tensor).float().sigmoid()[0].cpu().tolist()
        elapsed = (time.perf_counter()-start)*1000
        ranking = sorted([dict(label=c, name=LABELS.get(c, c), score=float(s))
                          for c, s in zip(self.classes, values)], key=lambda x: x["score"], reverse=True)
        threshold = self.config["threshold"]
        return dict(checkpoint=self.checkpoint, model=self.config["model"], device=str(self.device),
            bbox_voc=box, threshold=threshold, ranking=ranking,
            selected_labels=[r["name"] for r in ranking if r["score"] >= threshold],
            inference_ms=elapsed, input_view=self.config["view"],
            whole_image_override=box is None and self.config["view"] == "person",
            note="独立 sigmoid 得分，不是校准概率；单帧动作分类，不利用视频时序。")


class CameraStream:
    """Camera is owned and released by its capture thread; no recording to disk."""
    def __init__(self, index, backend="自动", cv_module=None):
        if cv_module is None:
            import cv2 as cv_module
        self.cv = cv_module
        self.index, self.backend = index, backend
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.frame, self.error = None, None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def _run(self):
        cap = None
        try:
            backend = {"自动": self.cv.CAP_ANY, "DirectShow": self.cv.CAP_DSHOW,
                       "MSMF": self.cv.CAP_MSMF}[self.backend]
            cap = self.cv.VideoCapture(self.index, backend)
            if not cap.isOpened():
                raise RuntimeError("无法打开摄像头：检查设备编号、Windows 相机权限及设备是否被其他程序占用。")
            failures = 0
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    failures += 1
                    if failures >= 10:
                        raise RuntimeError("摄像头读取失败或设备已断开")
                    self.stop_event.wait(.05)
                    continue
                failures = 0
                image = Image.fromarray(self.cv.cvtColor(frame, self.cv.COLOR_BGR2RGB))
                with self.lock:
                    self.frame = image
                self.stop_event.wait(.02)
        except Exception as exc:
            with self.lock:
                self.error = str(exc)
        finally:
            if cap is not None:
                cap.release()

    def read_latest(self):
        with self.lock:
            return self.frame.copy() if self.frame else None, self.error

    def stop(self):
        self.stop_event.set()
