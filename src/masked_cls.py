"""E2：针对 MACO 单材料标注的两处训练改动（对照 Ultralytics 8.4.220 源码）。

1. 类别屏蔽损失（--masked-cls）：MACO 每张图只标该图材料，画面里别的材料没标。
   联合训练时这些没标的别类目标在别类通道上被当成背景惩罚。这里让每张图只在本类通道上算分类 BCE，
   别类通道的损失乘 0。正样本只出现在本类通道，框回归和 DFL 损失不动。
   实现：v8DetectionLoss.get_assigned_targets_and_loss 里 bce_loss (bs, anchors, nc) 会乘 self.class_weights
   （形状可广播），临时把它设成按 batch["im_file"] 生成的 (bs, 1, nc) 0/1 掩码。
2. 同材料 mosaic（--samemat-mosaic）：mosaic 拼图的 im_file 只记第一张，混了材料时掩码就错了。
   让另外 3 张只从同一材料里抽。

两处都是给 Ultralytics 的类打补丁（不是子类），所以保存的 best.pt 仍是标准 DetectionModel，评测不用额外导入。
Linux 上 dataloader worker 是 fork 出来的，补丁会带过去；Windows 本机冒烟用 --workers 0。
"""
import random
from pathlib import Path

import torch

PREFIX = {"Rebar": 0, "Pipe": 1, "Tube": 2}  # 与 configs 里 names 的编号一致：0 rebar, 1 steel_pipe, 2 square_tube


def material_idx(path):
    name = Path(path).name
    for k, v in PREFIX.items():
        if name.startswith(k):
            return v
    raise ValueError(f"无法从文件名判断材料：{path}")


def enable_masked_cls():
    from ultralytics.utils.loss import v8DetectionLoss
    if getattr(v8DetectionLoss, "_masked_patched", False):
        return
    orig = v8DetectionLoss.get_assigned_targets_and_loss

    def patched(self, preds, batch, **kw):
        files = batch.get("im_file")
        if files is None or self.nc == 1:
            return orig(self, preds, batch, **kw)
        mats = torch.tensor([material_idx(f) for f in files], device=self.device)
        mask = torch.nn.functional.one_hot(mats, self.nc).to(preds["scores"].dtype).view(len(files), 1, self.nc)
        saved = self.class_weights
        self.class_weights = mask if saved is None else mask * saved
        try:
            return orig(self, preds, batch, **kw)
        finally:
            self.class_weights = saved

    v8DetectionLoss.get_assigned_targets_and_loss = patched
    v8DetectionLoss._masked_patched = True
    print("[E2] 类别屏蔽损失已启用：每张图只在本材料通道上算分类损失")


def enable_samemat_mosaic():
    from ultralytics.data.augment import Mosaic
    if getattr(Mosaic, "_samemat_patched", False):
        return
    orig_params = Mosaic.get_params

    def pools(self):
        if not hasattr(self, "_mat_pools"):
            p = {}
            for i, f in enumerate(self.dataset.im_files):
                p.setdefault(material_idx(f), []).append(i)
            self._mat_pools = p
        return self._mat_pools

    def get_params(self, labels):
        self._cur_mat = material_idx(labels["im_file"])
        return orig_params(self, labels)

    def get_indexes(self):
        # 原版有 buffer 时从最近读过的图里抽（只为读盘局部性）；这里一律从同材料的全部训练图里均匀抽
        pool = pools(self)[self._cur_mat]
        return [random.choice(pool) for _ in range(self.n - 1)]

    Mosaic.get_params = get_params
    Mosaic.get_indexes = get_indexes
    Mosaic._samemat_patched = True
    print("[E2] 同材料 mosaic 已启用")
