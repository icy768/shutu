"""R2：WIoU v3 回归损失（Tong et al. 2023, Wise-IoU），替换 Ultralytics BboxLoss 里的 CIoU 项。

对照作者官方实现 github.com/Instinct323/Wise-IoU 的 iou.py（IoU_Cal.WIoU，monotonous=False）：
  L_IoU  = 1 − IoU
  v1     = exp(ρ²(中心) / c²(最小外接框对角线，detach)) · L_IoU
  β      = L_IoU.detach() / L̄_IoU            （L̄_IoU 是训练中 L_IoU 均值的滑动平均，初值 1）
  v3     = v1 · β / (δ · α^(β − δ))，α = 1.9，δ = 3（官方默认）
  滑动平均动量 m = 1 − 0.05^(1/(n·t))：n 为每轮 batch 数，t 为 mAP 上升明显变慢的轮数。
  本数据：n = ceil(1819/8) = 228；t = 30（E2 训练曲线上 mAP50-95 约在 25–30 轮后趋平；训练前定好）。
只改回归损失的 IoU 项：DFL、TaskAlignedAssigner 里的 IoU（CIoU）都不动。
滑动平均只在训练时更新（torch.is_grad_enabled()；验证损失在 no_grad 下算，不更新）。
续训时滑动平均会从 1 重新开始（criterion 不随权重保存）。
"""
import math

import torch

STATE = {"mean": 1.0, "momentum": 1 - math.pow(0.05, 1 / (228 * 30)), "alpha": 1.9, "delta": 3.0, "steps": 0}


def wiou_v3(pred, target, eps=1e-7):
    """pred, target: (N, 4) xyxy。返回逐框的 WIoU v3 损失 (N,)。"""
    x1 = torch.maximum(pred[:, 0], target[:, 0])
    y1 = torch.maximum(pred[:, 1], target[:, 1])
    x2 = torch.minimum(pred[:, 2], target[:, 2])
    y2 = torch.minimum(pred[:, 3], target[:, 3])
    inter = (x2 - x1).clamp(0) * (y2 - y1).clamp(0)
    ap = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
    at = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])
    l_iou = 1 - inter / (ap + at - inter + eps)
    cw = torch.maximum(pred[:, 2], target[:, 2]) - torch.minimum(pred[:, 0], target[:, 0])
    ch = torch.maximum(pred[:, 3], target[:, 3]) - torch.minimum(pred[:, 1], target[:, 1])
    l2_box = (cw ** 2 + ch ** 2).detach() + eps
    l2_center = ((pred[:, 0] + pred[:, 2] - target[:, 0] - target[:, 2]) ** 2 +
                 (pred[:, 1] + pred[:, 3] - target[:, 1] - target[:, 3]) ** 2) / 4
    v1 = torch.exp(l2_center / l2_box) * l_iou
    if torch.is_grad_enabled() and l_iou.numel():
        m = STATE["momentum"]
        STATE["mean"] = (1 - m) * STATE["mean"] + m * l_iou.detach().mean().item()
        STATE["steps"] += 1
    beta = l_iou.detach() / STATE["mean"]
    a, d = STATE["alpha"], STATE["delta"]
    return v1 * beta / (d * torch.pow(a, beta - d))


def enable_wiou_v3():
    from ultralytics.utils.loss import BboxLoss
    if getattr(BboxLoss, "_wiou_patched", False):
        return
    orig = BboxLoss.forward

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum,
                fg_mask, imgsz, stride):
        # 先调原函数拿 DFL（以及形状一致的 CIoU 项，丢掉），再用 WIoU v3 重算 IoU 项
        _, loss_dfl = orig(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores,
                           target_scores_sum, fg_mask, imgsz, stride)
        idx = fg_mask.nonzero(as_tuple=True)
        weight = target_scores[idx].sum(-1)
        loss = wiou_v3(pred_bboxes[idx].float(), target_bboxes[idx].float())
        loss_iou = (loss * weight).sum() / target_scores_sum
        if STATE["steps"] in (1, 500, 5000):
            print(f"[R2] WIoU v3 第 {STATE['steps']} 步：L_IoU 滑动均值 {STATE['mean']:.4f}，本 batch 前景框 {loss.numel()}", flush=True)
        return loss_iou, loss_dfl

    BboxLoss.forward = forward
    BboxLoss._wiou_patched = True
    print(f"[R2] WIoU v3 已启用（α={STATE['alpha']}，δ={STATE['delta']}，动量 {STATE['momentum']:.3e}）")
