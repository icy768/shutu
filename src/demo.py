"""答辩演示：离线桌面程序（Tkinter，无需网络/浏览器）。

python src/demo.py --weights runs/jointB_s640/weights/best.pt
python src/demo.py --weights runs/rebar_s640/weights/best.pt --folder data/yolo/images/rebar

功能：打开图片/文件夹，←/→ 切换；显示检测框或中心点、计数、推理耗时；
B 套（按材料分类）模型会按框投票识别材料，并按材料自动切换置信度阈值（读 --thresholds json）；
若图片有标注文件，同时显示真值与误差。模型在启动时加载，避免现场等待。
"""
import argparse
import json
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
CN = {"rebar": "钢筋", "steel_pipe": "圆钢管", "square_tube": "方钢管", "item": "目标"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def imread(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def gt_count(p):
    parts = list(Path(p).parts)
    if "images" not in parts:
        return None
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    lp = Path(*parts).with_suffix(".txt")
    return sum(1 for l in lp.read_text().splitlines() if l.strip()) if lp.exists() else None


class App:
    def __init__(self, root, args):
        self.root, self.args = root, args
        self.model = YOLO(args.weights)
        self.names = self.model.names
        self.thr = {"default": args.conf}
        if args.thresholds and Path(args.thresholds).exists():
            self.thr.update(json.loads(Path(args.thresholds).read_text(encoding="utf-8")))
        # 预热，避免第一张图慢
        self.model.predict(np.zeros((640, 640, 3), np.uint8), imgsz=args.imgsz, verbose=False)
        self.files, self.idx, self.cache = [], 0, None

        root.title("建筑材料密集堆叠计数")
        root.geometry("1280x860")
        bar = ttk.Frame(root, padding=6)
        bar.pack(side=tk.TOP, fill=tk.X)
        ttk.Button(bar, text="打开图片", command=self.open_file).pack(side=tk.LEFT)
        ttk.Button(bar, text="打开文件夹", command=self.open_folder).pack(side=tk.LEFT, padx=4)
        ttk.Button(bar, text="◀ 上一张", command=lambda: self.step(-1)).pack(side=tk.LEFT, padx=4)
        ttk.Button(bar, text="下一张 ▶", command=lambda: self.step(1)).pack(side=tk.LEFT)
        ttk.Label(bar, text="  置信度阈值").pack(side=tk.LEFT)
        self.conf = tk.DoubleVar(value=args.conf)
        self.auto = tk.BooleanVar(value=True)
        ttk.Scale(bar, from_=0.05, to=0.9, variable=self.conf, length=160,
                  command=lambda _: (self.auto.set(False), self.redraw())).pack(side=tk.LEFT)
        self.conf_lbl = ttk.Label(bar, width=5)
        self.conf_lbl.pack(side=tk.LEFT)
        ttk.Checkbutton(bar, text="按材料自动阈值", variable=self.auto, command=self.redraw).pack(side=tk.LEFT)
        self.dots = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="中心点显示", variable=self.dots, command=self.redraw).pack(side=tk.LEFT, padx=6)

        self.info = tk.Label(root, font=("Microsoft YaHei", 20, "bold"), anchor="w", padx=10)
        self.info.pack(side=tk.TOP, fill=tk.X)
        self.sub = tk.Label(root, font=("Microsoft YaHei", 11), anchor="w", padx=10, fg="#555")
        self.sub.pack(side=tk.TOP, fill=tk.X)
        self.canvas = tk.Label(root, bg="#222")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        root.bind("<Left>", lambda e: self.step(-1))
        root.bind("<Right>", lambda e: self.step(1))
        root.bind("<Configure>", lambda e: self.redraw() if e.widget is root else None)
        if args.folder:
            self.load_folder(Path(args.folder))
        self.info.config(text="请打开图片")

    def open_file(self):
        p = filedialog.askopenfilename(filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp")])
        if p:
            self.files, self.idx = [Path(p)], 0
            self.run()

    def open_folder(self):
        d = filedialog.askdirectory()
        if d:
            self.load_folder(Path(d))

    def load_folder(self, d):
        self.files = sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)
        self.idx = 0
        if self.files:
            self.run()

    def step(self, k):
        if self.files:
            self.idx = (self.idx + k) % len(self.files)
            self.run()

    def run(self):
        p = self.files[self.idx]
        im = imread(p)
        t0 = time.perf_counter()
        r = self.model.predict(im, imgsz=self.args.imgsz, conf=0.05, iou=self.args.iou,
                               max_det=self.args.max_det, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000
        b = r.boxes
        self.cache = dict(path=p, im=im, xyxy=b.xyxy.cpu().numpy(), conf=b.conf.cpu().numpy(),
                          cls=b.cls.cpu().numpy().astype(int), ms=ms, gt=gt_count(p))
        self.redraw()

    def material(self, keep):
        c = self.cache
        if len(self.names) == 1 or not keep.any():
            return None
        # 按置信度加权投票
        votes = np.bincount(c["cls"][keep], weights=c["conf"][keep], minlength=len(self.names))
        return self.names[int(votes.argmax())], votes / votes.sum()

    def redraw(self):
        c = self.cache
        if c is None:
            return
        # 先用默认阈值识别材料，再切到该材料阈值
        mat = self.material(c["conf"] >= self.thr["default"])
        if self.auto.get():
            t = self.thr.get(mat[0], self.thr["default"]) if mat else self.thr["default"]
            self.conf.set(t)
        t = self.conf.get()
        self.conf_lbl.config(text=f"{t:.2f}")
        keep = c["conf"] >= t
        n = int(keep.sum())

        im = c["im"].copy()
        h, w = im.shape[:2]
        th = max(1, round(max(h, w) / 900))
        for (x1, y1, x2, y2) in c["xyxy"][keep].astype(int):
            if self.dots.get():
                cv2.circle(im, ((x1 + x2) // 2, (y1 + y2) // 2), max(3, (x2 - x1) // 6), (0, 0, 255), -1)
            else:
                cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 255), th)
        txt = f"计数：{n}"
        if mat:
            txt += f"    材料：{CN.get(mat[0], mat[0])}（{mat[1].max() * 100:.0f}%）"
        if c["gt"] is not None:
            err = n - c["gt"]
            txt += f"    真值：{c['gt']}    误差：{err:+d}（{abs(err) / max(c['gt'], 1) * 100:.1f}%）"
        self.info.config(text=txt)
        self.sub.config(text=f"{c['path'].name}   [{self.idx + 1}/{len(self.files)}]   "
                             f"推理 {c['ms']:.0f} ms   阈值 {t:.2f}{'（按材料自动）' if self.auto.get() else ''}")

        cw, ch = max(self.canvas.winfo_width(), 200), max(self.canvas.winfo_height(), 200)
        s = min(cw / w, ch / h)
        im = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        self.tkimg = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))
        self.canvas.config(image=self.tkimg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--folder")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25, help="默认阈值；建议填 evaluate.py 在验证集上选出的值")
    ap.add_argument("--thresholds", help='分材料阈值 json，如 {"rebar":0.31,"steel_pipe":0.4}')
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=2000)
    args = ap.parse_args()
    root = tk.Tk()
    App(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
