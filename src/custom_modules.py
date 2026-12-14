"""自定义网络模块（R1 门控 ECA），以及把它们注册进 Ultralytics 的 parse_model。

不改 Ultralytics 安装目录：parse_model 用 globals()[名字] 找模块，所以把类挂到 ultralytics.nn.tasks 模块上即可。
保存的权重里记的是本模块的类路径（custom_modules.GatedECA），所以训练、评测、选权重的脚本都要先 import 本模块。
"""
import torch
import torch.nn as nn


class GatedECA(nn.Module):
    """零初始化门控 ECA：out = x + γ·(x·w − x)，w = sigmoid(Conv1d_k(GAP(x)))，γ 初始为 0。

    训练开始时 γ = 0，输出恒等于输入，与基线完全等价；γ 的梯度为 Σ x·(w − 1)，不为 0，所以能离开 0。
    ECA 卷积核 k = 3、无偏置；通道数不变，parse_model 走默认分支（c2 = ch[f]），不需要传通道数。
    """

    def __init__(self, k=3):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        y = self.pool(x)  # (b, c, 1, 1)
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)  # 沿通道做 1D 卷积
        return x + self.gamma * (x * y.sigmoid() - x)


class RenamedHead(nn.Module):
    """把预训练模型的层号整体平移后再交给 Ultralytics 的 BaseModel.load（如 yolo11s.pt 的 model.23.* -> model.26.*）。

    只包一层：state_dict 里改名，model / names / is_fused 透传，这样 BaseModel.load 里按源检测头宽度重建分类分支、
    按名字和形状取交集的逻辑都照常执行，和基线从 yolo11s.pt 迁移的方式完全一致。
    """

    def __init__(self, src, mapping):
        super().__init__()
        self.src = src
        self.mapping = {f"model.{a}.": f"model.{b}." for a, b in mapping.items()}
        self.names = getattr(src, "names", {})

    @property
    def model(self):
        return self.src.model

    def is_fused(self):
        return self.src.is_fused()

    def float(self):
        self.src.float()
        return self

    def state_dict(self, *a, **k):
        out = {}
        for key, v in self.src.state_dict().items():
            for old, new in self.mapping.items():
                if key.startswith(old):
                    key = new + key[len(old):]
                    break
            out[key] = v
        return out


def register():
    import ultralytics.nn.tasks as T
    T.GatedECA = GatedECA


register()
