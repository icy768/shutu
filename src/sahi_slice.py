"""SAHI 式切片推理（Akyon et al., 2022），按 sahi 库默认做法自己实现，便于批量推理和接入 evaluate.py。

流程（与 sahi.predict.get_sliced_prediction 一致）：
  1. 图像先按长边缩放到 slice_long（0 表示不缩放），控制切片里目标的像素尺度；
  2. 切成 slice×slice 的块，相邻块重叠 overlap（默认 0.2）；最后一块贴边回退，不补零；
  3. 每块单独推理（块内照常做 YOLO 的 NMS），所有块一个 batch 送进 GPU；
  4. 可选再加一次整图推理（sahi 的 perform_standard_pred，默认开），负责大目标；
  5. 所有框映射回原图坐标，按类别做 GREEDYNMM：置信度从高到低，与当前框 IOS（交集/较小框面积）≥ 阈值的框
     并入当前框（外接框，置信度取最高）。IOS 能把块边缘被截断的半个目标并到完整框上。
计数只看合并后的框数，GREEDYNMM 与同阈值的贪心 NMS 框数相同；mAP 用合并后的外接框。
"""
import cv2
import numpy as np
import torch


def tile_starts(n, size, overlap):
    """一维切片起点：步长 size*(1-overlap)，最后一块贴边。n <= size 时只有一块。"""
    if n <= size:
        return [0]
    step = max(1, int(size * (1 - overlap)))
    s = list(range(0, n - size, step))
    return s + [n - size]


def greedy_nmm(boxes, scores, cls, thr):
    """按类别的贪心 NMM（IOS 度量）。输入已按置信度降序。返回合并后的 boxes, scores, cls（仍降序）。"""
    if len(boxes) == 0:
        return boxes, scores, cls
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    b = torch.as_tensor(boxes, device=dev, dtype=torch.float32)
    c = torch.as_tensor(cls, device=dev)
    area = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    lt = torch.max(b[:, None, :2], b[None, :, :2])
    rb = torch.min(b[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(2)
    ios = inter / torch.min(area[:, None], area[None, :]).clamp(min=1e-6)
    match = ((ios >= thr) & (c[:, None] == c[None, :])).cpu().numpy()
    del b, c, area, lt, rb, inter, ios

    done = np.zeros(len(boxes), bool)
    ob, os_, oc = [], [], []
    for i in range(len(boxes)):
        if done[i]:
            continue
        m = match[i] & ~done
        m[i] = True
        done |= m
        g = boxes[m]
        ob.append([g[:, 0].min(), g[:, 1].min(), g[:, 2].max(), g[:, 3].max()])
        os_.append(scores[i])
        oc.append(cls[i])
    return np.array(ob, np.float32), np.array(os_, np.float32), np.array(oc)


def _boxes(r):
    if r.boxes is None or len(r.boxes) == 0:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int)
    return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)


def plain_predict(model, img, imgsz, conf, iou, max_det, **kw):
    """整图推理，返回 (xyxy, conf, cls, (h, w))，按置信度降序。kw 透传给 predict（如 YOLO26 的 nms=False）。"""
    r = model.predict(img, imgsz=imgsz, conf=conf, iou=iou, max_det=max_det, verbose=False, **kw)[0]
    b, s, c = _boxes(r)
    o = np.argsort(-s, kind="stable")
    return b[o], s[o], c[o], r.orig_shape


def sliced_predict(model, path, slice_size, slice_long, overlap, full_imgsz, conf, iou, max_det, merge_thr):
    """切片推理，返回 (xyxy, conf, cls, (h, w), n_tiles)，坐标在原图上，按置信度降序。"""
    im = cv2.imread(str(path))
    h, w = im.shape[:2]
    s = 1.0
    if slice_long and max(h, w) != slice_long:
        s = slice_long / max(h, w)
        im_s = cv2.resize(im, (round(w * s), round(h * s)),
                          interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    else:
        im_s = im
    hs, ws = im_s.shape[:2]
    tiles, offs = [], []
    for y in tile_starts(hs, slice_size, overlap):
        for x in tile_starts(ws, slice_size, overlap):
            tiles.append(np.ascontiguousarray(im_s[y:y + slice_size, x:x + slice_size]))
            offs.append((x, y))

    B, S, C = [], [], []
    for k in range(0, len(tiles), 16):  # 一次最多 16 块，控制显存
        for r, (x, y) in zip(model.predict(tiles[k:k + 16], imgsz=slice_size, conf=conf, iou=iou,
                                           max_det=max_det, verbose=False), offs[k:k + 16]):
            b, sc, c = _boxes(r)
            B.append((b + np.array([x, y, x, y], np.float32)) / s)
            S.append(sc)
            C.append(c)
    if full_imgsz:
        b, sc, c, _ = plain_predict(model, im, full_imgsz, conf, iou, max_det)
        B.append(b), S.append(sc), C.append(c)
    b, sc, c = np.concatenate(B), np.concatenate(S), np.concatenate(C)
    o = np.argsort(-sc, kind="stable")
    b, sc, c = greedy_nmm(b[o], sc[o], c[o], merge_thr)
    return b[:max_det], sc[:max_det], c[:max_det], (h, w), len(tiles)


def soft_nms_gaussian(boxes, scores, cls, sigma, floor):
    """按类别的 Gaussian Soft-NMS（Bodla et al., 2017）。输入是几乎未抑制的框（推理时 NMS IoU 设 0.95）。
    每次取剩余框里分数最高的保留，其余同类框分数乘 exp(-IoU²/σ)，分数低于 floor 的丢掉。返回按新分数降序。"""
    if len(boxes) == 0:
        return boxes, scores, cls
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ob, os_, oc = [], [], []
    for k in np.unique(cls):
        idx = np.where(cls == k)[0]
        b = torch.as_tensor(boxes[idx], device=dev, dtype=torch.float32)
        s = torch.as_tensor(scores[idx], device=dev, dtype=torch.float32).clone()
        area = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
        lt = torch.max(b[:, None, :2], b[None, :, :2])
        rb = torch.min(b[:, None, 2:], b[None, :, 2:])
        inter = (rb - lt).clamp(min=0).prod(2)
        decay = torch.exp(-(inter / (area[:, None] + area[None, :] - inter).clamp(min=1e-6)) ** 2 / sigma)
        del lt, rb, inter
        alive = torch.ones(len(idx), dtype=torch.bool, device=dev)
        keep, kept_s = [], []
        neg = torch.tensor(-1.0, device=dev)
        for _ in range(len(idx)):
            i = int(torch.argmax(torch.where(alive, s, neg)))
            si = float(s[i])
            if not alive[i] or si < floor:
                break
            keep.append(i), kept_s.append(si)
            alive[i] = False
            s = torch.where(alive, s * decay[i], s)
            alive &= s >= floor
        keep = np.array(keep, int)
        ob.append(boxes[idx][keep]), os_.append(np.array(kept_s, np.float32)), oc.append(np.full(len(keep), k))
    b, s, c = np.concatenate(ob), np.concatenate(os_), np.concatenate(oc)
    o = np.argsort(-s, kind="stable")
    return b[o], s[o], c[o]
