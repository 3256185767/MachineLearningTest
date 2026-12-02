"""Tkinter image/camera demo. Launch manually; camera opens only after clicking."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageTk

from src.visual_inference import Predictor, CameraStream

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "results/willow_resnet18_seed42/best.pt"


def result_image(frame, result):
    """Portable PNG of the exact classified frame, box and score bars."""
    canvas = Image.new("RGB", (1200, 760), "#f5f7fa")
    draw = ImageDraw.Draw(canvas)
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    font = ImageFont.truetype(str(font_path), 20) if font_path.exists() else ImageFont.load_default()
    small = ImageFont.truetype(str(font_path), 15) if font_path.exists() else font
    preview = frame.copy().convert("RGB")
    preview.thumbnail((760, 650))
    left, top = (780-preview.width)//2, 80+(650-preview.height)//2
    canvas.paste(preview, (left, top))
    if result["bbox_voc"]:
        x0,y0,x1,y1 = result["bbox_voc"]
        sx,sy = preview.width/frame.width, preview.height/frame.height
        draw.rectangle((left+(x0-1)*sx,top+(y0-1)*sy,left+x1*sx,top+y1*sy), outline="#dc2626",width=3)
    selected = "、".join(result["selected_labels"]) or "没有动作达到阈值"
    draw.text((24,20), "识别结果："+selected, font=font, fill="#172033")
    draw.text((24,50), f"{result['model']} | {result['device']} | 阈值 {result['threshold']:.2f}",font=small,fill="#475569")
    for i,row in enumerate(result["ranking"]):
        y=110+i*72
        draw.text((800,y),f"{row['name']}  {row['score']:.1%}",font=font,fill="#172033")
        draw.rectangle((800,y+35,1160,y+48),fill="#dbe2ea")
        draw.rectangle((800,y+35,800+360*row['score'],y+48),fill="#2563eb")
    draw.text((800,660),"sigmoid 得分，不是校准概率",font=small,fill="#475569")
    return canvas


class App:
    def __init__(self, root, checkpoint=DEFAULT_MODEL, allow_cpu=False):
        self.root, self.allow_cpu = root, allow_cpu
        root.title("人体静态图像行为识别 · 图片 / 摄像头")
        root.geometry("1240x800")
        root.minsize(1000,700)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.engine = None
        self.camera = None
        self.frame = None
        self.roi = None
        self.drag_start = None
        self.revision = 0
        self.last_result = None
        self.last_frame = None
        self.next_infer = 0
        self.source = "未选择图片"
        self.model_path = tk.StringVar(value=str(checkpoint))
        self.status = tk.StringVar(value="正在初始化…")
        self.whole = tk.BooleanVar(value=False)
        self.auto = tk.BooleanVar(value=False)
        self.index = tk.StringVar(value="0")
        self.backend = tk.StringVar(value="自动")
        self.build_ui()
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.load_model()
        root.after(50,self.tick)

    def build_ui(self):
        header=ttk.Frame(self.root,padding=10);header.pack(fill="x")
        ttk.Label(header,text="模型检查点").pack(side="left")
        paths=sorted(str(p) for p in (ROOT/"results").rglob("best.pt"))
        ttk.Combobox(header,textvariable=self.model_path,values=paths,width=75).pack(side="left",padx=8,fill="x",expand=True)
        ttk.Button(header,text="浏览 .pt",command=self.browse_model).pack(side="left",padx=4)
        ttk.Button(header,text="加载模型",command=self.load_model).pack(side="left")
        bar=ttk.Frame(self.root,padding=(10,0,10,8));bar.pack(fill="x")
        ttk.Button(bar,text="选择图片",command=self.open_image).pack(side="left")
        ttk.Label(bar,text="  摄像头编号").pack(side="left")
        ttk.Spinbox(bar,from_=0,to=9,textvariable=self.index,width=3).pack(side="left")
        ttk.Combobox(bar,textvariable=self.backend,values=["自动","DirectShow","MSMF"],state="readonly",width=11).pack(side="left",padx=5)
        ttk.Button(bar,text="打开摄像头",command=self.start_camera).pack(side="left")
        ttk.Button(bar,text="停止 / 保留当前帧",command=self.stop_camera).pack(side="left",padx=4)
        ttk.Checkbutton(bar,text="连续识别（约 2 次/秒）",variable=self.auto).pack(side="left",padx=5)
        actions=ttk.Frame(self.root,padding=(10,0,10,8));actions.pack(fill="x")
        ttk.Button(actions,text="识别当前图片 / 帧",command=self.infer).pack(side="left")
        ttk.Button(actions,text="清除人物框",command=self.clear_roi).pack(side="left",padx=6)
        ttk.Checkbutton(actions,text="整图识别（目标尽量占满画面）",variable=self.whole,command=self.mode_change).pack(side="left")
        ttk.Button(actions,text="保存结果 PNG + JSON",command=self.save_result).pack(side="right")
        body=ttk.Frame(self.root,padding=10);body.pack(fill="both",expand=True)
        self.preview=tk.Canvas(body,bg="#e7edf3",highlightthickness=0)
        self.preview.pack(side="left",fill="both",expand=True,padx=(0,12))
        self.preview.bind("<ButtonPress-1>",self.begin_box)
        self.preview.bind("<B1-Motion>",self.drag_box)
        self.preview.bind("<ButtonRelease-1>",self.end_box)
        self.preview.bind("<Configure>",lambda e:self.draw_preview())
        right=ttk.Frame(body,width=330);right.pack(side="right",fill="y");right.pack_propagate(False)
        self.model_info=ttk.Label(right,text="尚未加载模型",wraplength=320);self.model_info.pack(fill="x",pady=5)
        self.answer=ttk.Label(right,text="拖框选择目标人物后点击识别",wraplength=320,font=("Microsoft YaHei",12));self.answer.pack(fill="x",pady=8)
        self.result_preview=ttk.Label(right);self.result_preview.pack()
        ttk.Label(right,text="上一识别帧（与下方得分对应）").pack(pady=4)
        self.scores=tk.Canvas(right,height=280,width=320,bg="white",highlightthickness=0);self.scores.pack(fill="x",pady=8)
        ttk.Label(right,text="红框指定目标，不自动跟踪。\n逐帧分类，不利用时序；得分非校准概率。",wraplength=320).pack(fill="x")
        ttk.Label(self.root,textvariable=self.status,padding=10,wraplength=1200).pack(fill="x")

    def invalidate(self):
        self.revision+=1
        self.last_result=self.last_frame=None
        self.answer.configure(text="等待识别")
        self.result_preview.configure(image="")
        self.scores.delete("all")

    def browse_model(self):
        path=filedialog.askopenfilename(initialdir=ROOT/"results",filetypes=[("模型检查点","*.pt")])
        if path:self.model_path.set(path);self.load_model()

    def load_model(self):
        if self.future:
            self.status.set("当前任务处理中，请稍后再加载模型")
            return
        path=Path(self.model_path.get()).expanduser().resolve()
        if not path.is_file():
            self.status.set("未找到检查点，请浏览并选择本项目训练产生的 .pt 文件")
            return
        self.auto.set(False);self.invalidate();self.engine=None
        self.model_info.configure(text="正在加载模型…")
        self.status.set("正在加载："+str(path))
        self.task_kind="load"
        self.future=self.pool.submit(Predictor,path,self.allow_cpu)

    def open_image(self):
        path=filedialog.askopenfilename(filetypes=[("图片","*.jpg *.jpeg *.png *.bmp *.webp"),("所有文件","*.*")])
        if not path:return
        try:
            with Image.open(path) as im: image=ImageOps.exif_transpose(im).convert("RGB")
        except Exception as exc:messagebox.showerror("图片读取失败",str(exc));return
        self.stop_camera();self.frame=image;self.roi=None;self.source=path
        self.invalidate();self.draw_preview();self.status.set("已打开图片；拖框选择目标人物，或勾选整图识别")

    def start_camera(self):
        if self.camera and self.camera.thread.is_alive():
            self.status.set("摄像头正在运行或释放中，请先停止并稍等")
            return
        try:
            index=int(self.index.get())
            if index<0:raise ValueError("设备编号必须非负")
            self.camera=CameraStream(index,self.backend.get())
        except Exception as exc:messagebox.showerror("摄像头",str(exc));return
        self.frame=None;self.roi=None;self.source=f"camera:{index}"
        self.invalidate();self.camera.start();self.status.set("正在打开摄像头…")

    def stop_camera(self):
        self.auto.set(False)
        if self.camera:self.camera.stop()
        self.status.set("摄像头已请求停止；保留最后一帧，可继续识别")

    def clear_roi(self):
        self.roi=None;self.invalidate();self.draw_preview()

    def mode_change(self):
        self.roi=None;self.invalidate();self.draw_preview()

    def image_point(self,event):
        if self.frame is None:return None
        left,top,w,h=self.display_rect
        return (max(0,min(1,(event.x-left)/w)),max(0,min(1,(event.y-top)/h)))

    def begin_box(self,event):
        if self.frame is None:return
        if self.engine and self.engine.config["view"]=="image":
            self.status.set("当前模型按整图训练，不使用人物框");return
        self.drag_start=self.image_point(event);self.whole.set(False);self.invalidate()

    def drag_box(self,event):
        if self.drag_start is None:return
        end=self.image_point(event)
        self.roi=(*map(min,zip(self.drag_start,end)),*map(max,zip(self.drag_start,end)))
        self.draw_preview()

    def end_box(self,event):
        if self.drag_start is None:return
        self.drag_box(event);self.drag_start=None
        x0,y0,x1,y1=self.roi
        if (x1-x0)*self.frame.width<3 or (y1-y0)*self.frame.height<3:self.roi=None
        self.draw_preview()

    def draw_preview(self):
        self.preview.delete("all")
        if self.frame is None:
            self.preview.create_text(280,180,text="选择图片，或点击打开摄像头",fill="#475569",font=("Microsoft YaHei",16));return
        w,h=max(1,self.preview.winfo_width()),max(1,self.preview.winfo_height())
        image=self.frame.copy();image.thumbnail((w,h))
        left,top=(w-image.width)//2,(h-image.height)//2
        self.display_rect=(left,top,image.width,image.height)
        self.photo=ImageTk.PhotoImage(image)
        self.preview.create_image(left,top,anchor="nw",image=self.photo)
        if self.roi:
            x0,y0,x1,y1=self.roi
            self.preview.create_rectangle(left+x0*image.width,top+y0*image.height,left+x1*image.width,top+y1*image.height,outline="#dc2626",width=3)

    def infer(self):
        if self.future:return
        if self.engine is None or self.frame is None:
            self.status.set("请先加载模型并选择图片或打开摄像头");return
        if self.roi is None and not self.whole.get() and self.engine.config["view"]=="person":
            self.status.set("请拖框选择目标人物，或勾选整图识别");return
        self.task_kind="infer";self.task_revision=self.revision
        self.task_frame=self.frame.copy();self.task_source=self.source
        self.future=self.pool.submit(self.engine.infer,self.task_frame,self.roi,self.whole.get())

    def show_result(self,result,frame):
        self.last_result,self.last_frame=result,frame
        selected="、".join(result["selected_labels"]) or "无动作达到阈值"
        self.answer.configure(text=f"识别：{selected}\n最高分：{result['ranking'][0]['name']}")
        thumb=frame.copy();thumb.thumbnail((310,110))
        self.result_photo=ImageTk.PhotoImage(thumb);self.result_preview.configure(image=self.result_photo)
        self.scores.delete("all")
        for i,row in enumerate(result["ranking"]):
            y=8+i*38
            self.scores.create_text(8,y,anchor="nw",text=f"{row['name']}  {row['score']:.1%}",font=("Microsoft YaHei",10))
            self.scores.create_rectangle(8,y+24,308,y+34,fill="#e2e8f0",outline="")
            self.scores.create_rectangle(8,y+24,8+300*row['score'],y+34,fill="#2563eb",outline="")
        self.status.set(f"识别完成 · {result['device']} · 前向及分数传回 {result['inference_ms']:.1f} ms · 阈值 {result['threshold']:.2f}")

    def tick(self):
        if self.camera and not self.camera.stop_event.is_set():
            image,error=self.camera.read_latest()
            if error:
                self.stop_camera();self.status.set(error)
            elif image is not None:
                self.frame=image;self.draw_preview()
        if self.future and self.future.done():
            future,self.future=self.future,None
            try:
                value=future.result()
                if self.task_kind=="load":
                    self.engine=value;self.clear_roi()
                    self.whole.set(value.config["view"]=="image")
                    self.model_info.configure(text=f"已加载 {value.config['model']} · {value.device}\n{Path(value.checkpoint).parent.name}")
                    self.status.set("模型就绪。选择图片或打开摄像头后识别。")
                elif self.task_revision==self.revision:
                    value['source']=self.task_source
                    self.show_result(value,self.task_frame)
            except Exception as exc:
                self.auto.set(False)
                if self.task_kind=="load":self.model_info.configure(text="模型加载失败")
                self.status.set("失败："+str(exc));messagebox.showerror("操作失败",str(exc))
            self.next_infer=time.monotonic()+.5
        if (self.auto.get() and self.camera and not self.camera.stop_event.is_set()
                and self.drag_start is None and time.monotonic()>=self.next_infer and not self.future):
            self.infer();self.next_infer=time.monotonic()+.5
        self.root.after(50,self.tick)

    def save_result(self):
        if self.last_result is None:self.status.set("请先完成一次识别");return
        path=filedialog.asksaveasfilename(defaultextension=".png",initialfile=f"prediction_{datetime.now():%Y%m%d_%H%M%S}.png",filetypes=[("PNG","*.png")])
        if not path:return
        dest=Path(path);meta=dest.with_suffix('.json')
        if meta.exists() and not messagebox.askyesno("覆盖确认",f"对应 JSON 已存在，覆盖？\n{meta}"):return
        try:
            result_image(self.last_frame,self.last_result).save(dest)
            meta.write_text(json.dumps(self.last_result,ensure_ascii=False,indent=2),encoding="utf-8")
            self.status.set("已保存结果图片与 JSON："+str(dest))
        except Exception as exc:messagebox.showerror("保存失败",str(exc))

    def close(self):
        if self.camera:self.camera.stop()
        self.pool.shutdown(wait=False,cancel_futures=True)
        self.root.destroy()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=DEFAULT_MODEL)
    parser.add_argument('--allow-cpu',action='store_true')
    args=parser.parse_args()
    root=tk.Tk();App(root,args.checkpoint,args.allow_cpu);root.mainloop()

if __name__=='__main__':
    main()

