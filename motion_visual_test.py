"""Tkinter video pose forecasting demo, styled after visual_test.py."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
from textwrap import wrap
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from PIL import Image, ImageDraw, ImageFont, ImageTk

from motion_prediction.visual_inference import MotionPreviewEngine, display_horizon, render_overlay

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results/motion_prediction"
PENN_MODEL = RESULTS / "forecast_gru_seed42/best.pt"
NTU_MODEL = RESULTS / "ntu120/forecast_gru_seed42/best.pt"
DEFAULT_MODEL = PENN_MODEL
MODEL_LABELS = {"penn_action": "Penn GRU", "ntu120": "NTU GRU"}
DEMO = RESULTS / "validation_diagnostics/1763/rgb.mp4"


def forecast_description(result, requested):
    shown = display_horizon(result, requested)
    if shown is None:
        return "当前帧暂无可用预测"
    kind = "橙色姿态保持" if result.get("forecast_method") == "last_pose" else "紫色 GRU"
    label = f"{kind} · 未来 +{shown} 帧"
    if shown != requested:
        label += f"（已选 +{requested}）"
    if result.get("forecast_origin_frame_index", result["frame_index"]) != result["frame_index"]:
        label += f"\n来自第 {result['forecast_origin_frame_index'] + 1} 帧 · 轨迹 {result['forecast_track_id']}"
    return label


def result_image(frame, result, horizon):
    canvas = Image.new("RGB", (1200, 760), "#f5f7fa")
    draw = ImageDraw.Draw(canvas)
    path = Path("C:/Windows/Fonts/msyh.ttc")
    font = ImageFont.truetype(str(path), 20) if path.exists() else ImageFont.load_default()
    small = ImageFont.truetype(str(path), 16) if path.exists() else font
    preview = render_overlay(frame, result, horizon)
    preview.thumbnail((780, 630))
    canvas.paste(preview, ((800-preview.width)//2, 90+(630-preview.height)//2))
    draw.text((24, 20), "人体未来姿态预测 · 视频测试", font=font, fill="#172033")
    draw.text((24, 55), "绿色为当前检测，紫色为 GRU，橙色为姿态保持", font=small, fill="#475569")
    lines = [f"当前帧 {result['frame_index'] + 1}/{result['video_frames']}", f"轨迹 ID：{result['track_id']}",
             f"有效关节：{result['valid_joints']}/12", f"历史：{result['history_frames']}/{result['history_required']} 帧",
             MODEL_LABELS.get(result.get("training_dataset"), "GRU"),
             *forecast_description(result, horizon).splitlines(), f"设备：{result['device']}", result['status']]
    y = 130
    for line in lines:
        for part in wrap(line, width=22):
            draw.text((810, y), part, font=small, fill="#172033")
            y += 27
        y += 12
    return canvas


class App:
    def __init__(self, root, checkpoint=DEFAULT_MODEL, allow_cpu=False):
        self.root, self.allow_cpu = root, allow_cpu
        root.title("人体未来姿态预测 · 视频测试")
        root.geometry("1240x800"); root.minsize(1000, 700)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None; self.engine = None; self.running = False
        self.frame = None; self.result = None; self.source = None; self.closed = False
        self.model_path = tk.StringVar(value=str(checkpoint))
        self.status = tk.StringVar(value="正在初始化…")
        self.horizon = tk.IntVar(value=10)
        self.build_ui()
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.load_model(); root.after(50, self.tick)

    def build_ui(self):
        header = ttk.Frame(self.root, padding=10); header.pack(fill="x")
        ttk.Label(header, text="预测模型检查点").pack(side="left")
        ttk.Button(header, text="Penn GRU", command=lambda: self.load_model(PENN_MODEL)).pack(side="left", padx=(8, 4))
        ttk.Button(header, text="NTU GRU", command=lambda: self.load_model(NTU_MODEL)).pack(side="left")
        ttk.Entry(header, textvariable=self.model_path, width=46).pack(side="left", padx=8, fill="x", expand=True)
        ttk.Button(header, text="浏览 .pt", command=self.browse_model).pack(side="left", padx=4)
        ttk.Button(header, text="加载模型", command=self.load_model).pack(side="left")
        bar = ttk.Frame(self.root, padding=(10, 0, 10, 8)); bar.pack(fill="x")
        ttk.Button(bar, text="选择视频", command=self.open_video).pack(side="left")
        ttk.Button(bar, text="打开完整人体示例", command=lambda:self.open_video(DEMO)).pack(side="left", padx=6)
        ttk.Button(bar, text="开始 / 继续", command=self.start).pack(side="left")
        ttk.Button(bar, text="暂停 / 保留当前帧", command=self.pause).pack(side="left", padx=6)
        ttk.Button(bar, text="从头播放", command=self.restart).pack(side="left")
        ttk.Label(bar, text="  查看未来帧 +").pack(side="left")
        self.steps = ttk.Spinbox(bar, from_=1, to=10, textvariable=self.horizon, width=4, command=self.draw_preview)
        self.steps.pack(side="left"); self.steps.bind("<Return>", lambda e:self.draw_preview())
        ttk.Button(bar, text="保存 PNG + JSON", command=self.save_result).pack(side="right")
        body = ttk.Frame(self.root, padding=10); body.pack(fill="both", expand=True)
        self.preview = tk.Canvas(body, bg="#e7edf3", highlightthickness=0)
        self.preview.pack(side="left", fill="both", expand=True, padx=(0, 12))
        self.preview.bind("<Configure>", lambda e:self.draw_preview())
        right = ttk.Frame(body, width=330); right.pack(side="right", fill="y"); right.pack_propagate(False)
        self.model_info = ttk.Label(right, text="正在加载模型…", wraplength=320)
        self.model_info.pack(fill="x", pady=5)
        self.answer = ttk.Label(right, text="选择包含完整人体的视频", wraplength=320, font=("Microsoft YaHei", 12))
        self.answer.pack(fill="x", pady=15)
        self.details = ttk.Label(right, text="", wraplength=320); self.details.pack(fill="x", pady=15)
        ttk.Label(right, text="绿色为当前检测，紫色为 GRU 预测，橙色为姿态保持。\n\n预测叠加在当前视频背景上。暂停后可切换未来步数。\n\n短时遮挡时显示此前预测仍覆盖的步数。切换人物后重新收集历史。", wraplength=320).pack(fill="x", pady=15)
        ttk.Label(self.root, textvariable=self.status, padding=10, wraplength=1200).pack(fill="x")

    def submit(self, kind, function, *args):
        self.kind = kind; self.future = self.pool.submit(function, *args)

    def browse_model(self):
        if self.future: return
        path = filedialog.askopenfilename(initialdir=ROOT / "results/motion_prediction", filetypes=[("检查点", "*.pt")])
        if path: self.load_model(path)

    def load_model(self, checkpoint=None):
        if self.future:
            self.status.set("任务处理中，请暂停并稍后加载模型"); return
        path = Path(self.model_path.get() if checkpoint is None else checkpoint).expanduser().resolve()
        if not path.is_file(): self.status.set("未找到检查点，请选择训练后的 GRU best.pt"); return
        self.model_path.set(str(path))
        self.running = False
        self.status.set("正在加载本地权重…")
        if self.engine is None:
            self.submit("load", MotionPreviewEngine, path, self.allow_cpu)
        else:
            self.submit("switch", self.engine.load_forecaster, path)

    def open_video(self, path=None):
        if self.future or self.engine is None:
            self.status.set("请等当前处理结束、模型就绪后选择视频"); return
        if path is None:
            path = filedialog.askopenfilename(filetypes=[("视频", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("所有文件", "*.*")])
        if not path: return
        self.running = False; self.source = str(path); self.frame = self.result = None
        self.answer.configure(text="等待开始处理视频")
        self.details.configure(text="")
        self.draw_preview(); self.status.set("正在打开视频…")
        self.submit("open", self.engine.open, path)

    def start(self):
        if self.future and self.kind in ("load", "switch", "open"):
            self.status.set("请等待模型或视频加载完成"); return
        if self.engine is None or self.source is None:
            self.status.set("请先加载模型并选择视频"); return
        self.running = True

    def pause(self):
        self.running = False; self.status.set("已暂停；当前正在处理的一帧完成后保留画面")

    def restart(self):
        if self.source: self.open_video(self.source)

    def selected_horizon(self):
        try: value = self.horizon.get()
        except tk.TclError: value = 10
        return max(1, min(self.result['future_frames'] if self.result else 10, value))

    def draw_preview(self):
        self.preview.delete("all")
        if self.frame is None:
            self.preview.create_text(300, 180, text="选择视频，或打开完整人体示例", fill="#475569", font=("Microsoft YaHei", 16)); return
        image = render_overlay(self.frame, self.result, self.selected_horizon())
        w, h = max(1, self.preview.winfo_width()), max(1, self.preview.winfo_height())
        image.thumbnail((w, h)); self.photo = ImageTk.PhotoImage(image)
        self.preview.create_image(w//2, h//2, image=self.photo)
        r = self.result
        self.answer.configure(text=r['status'])
        self.details.configure(text=f"帧 {r['frame_index'] + 1}/{r['video_frames']} · 源时间 {r['timestamp_s']:.2f}s\n轨迹 ID：{r['track_id']}\n有效身体点：{r['valid_joints']}/12\n历史：{r['history_frames']}/{r['history_required']} 帧\n{forecast_description(r, self.selected_horizon())}")

    def tick(self):
        if self.closed: return
        if self.future and self.future.done():
            future, self.future = self.future, None
            try:
                value = future.result()
                if self.kind in ("load", "switch"):
                    if self.kind == "load":
                        self.engine = value
                    spec = self.engine.spec
                    label = MODEL_LABELS[self.engine.training_dataset]
                    self.steps.configure(to=spec.future)
                    self.model_info.configure(text=f"Keypoint R-CNN + {label} · {self.engine.device}\n历史 {spec.history} 帧 → 未来 {spec.future} 帧")
                    if self.source:
                        self.open_video(self.source)
                    else:
                        self.status.set("模型就绪，请选择视频后点击开始")
                elif self.kind == "open":
                    self.status.set(f"视频就绪：{value['frames']} 帧，{value['fps']:.2f} FPS；点击开始")
                elif value is None:
                    self.running = False; self.status.set("视频处理结束；可保存当前结果或从头播放")
                else:
                    self.frame, self.result = value; self.draw_preview()
                    self.status.set(self.result['status'] + (" · 处理中" if self.running else " · 已暂停"))
            except Exception as exc:
                self.running = False
                if self.kind == "switch":
                    self.model_path.set(self.engine.checkpoint)
                self.status.set("失败：" + str(exc)); messagebox.showerror("操作失败", str(exc))
        if self.running and self.future is None and self.engine:
            self.submit("step", self.engine.step)
        self.root.after(50, self.tick)

    def save_result(self):
        if self.result is None: self.status.set("请先处理至少一帧"); return
        path = filedialog.asksaveasfilename(defaultextension=".png", initialfile=f"motion_{datetime.now():%Y%m%d_%H%M%S}.png", filetypes=[("PNG", "*.png")])
        if not path: return
        destination = Path(path); metadata = destination.with_suffix(".json")
        if metadata.exists() and not messagebox.askyesno("覆盖确认", f"覆盖已有 JSON？\n{metadata}"): return
        try:
            horizon = self.selected_horizon()
            shown = display_horizon(self.result, horizon)
            result_image(self.frame, self.result, horizon).save(destination)
            record = {**self.result, "requested_future_offset": horizon, "display_future_offset": shown,
                      "display_target_frame_index": self.result["frame_index"] + shown if shown is not None else None}
            metadata.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            self.status.set("已保存 PNG 与 JSON：" + str(destination))
        except Exception as exc: messagebox.showerror("保存失败", str(exc))

    def close(self):
        self.closed = True; self.running = False
        if self.engine: self.pool.submit(self.engine.close)
        self.pool.shutdown(wait=False, cancel_futures=False)
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    root = tk.Tk(); App(root, args.checkpoint, args.allow_cpu); root.mainloop()


if __name__ == "__main__":
    main()
