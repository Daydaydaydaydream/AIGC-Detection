import torch
import torch.nn as nn
import torch.nn.functional as F


def _extract_binary_logits(logits: torch.Tensor) -> torch.Tensor:
    """将 [B, 1, H, W]、[B, H, W] 或 [B, 2, H, W] 统一转为前景二分类 logits [B, H, W] (float32)。"""
    logits = logits.float()
    if logits.ndim == 4:
        if logits.shape[1] == 1:
            return logits[:, 0]
        if logits.shape[1] == 2:
            return logits[:, 1] - logits[:, 0]
        raise ValueError(f"Unsupported channel dim for binary segmentation: {logits.shape}")
    if logits.ndim == 3:
        return logits
    raise ValueError(f"Unsupported logits shape: {logits.shape}")


def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    """计算 Lovász 扩展梯度（严格非负，float32）。"""
    p = gt_sorted.numel()
    if p == 0:
        return gt_sorted.float()
    gt_f = gt_sorted.float()
    gts = gt_f.sum()
    intersection = gts - gt_f.cumsum(0)
    union = gts + (1.0 - gt_f).cumsum(0)
    jaccard = 1.0 - intersection / union.clamp(min=1e-7)
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard.clamp(min=0.0)


def _lovasz_hinge_flat(logits_flat: torch.Tensor, labels_flat: torch.Tensor) -> torch.Tensor:
    """严格非负的标准二分类 Lovász-Hinge。"""
    if logits_flat.numel() == 0:
        return logits_flat.sum() * 0.0
    signs = 2.0 * labels_flat.float() - 1.0
    errors = 1.0 - logits_flat.float() * signs
    errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
    gt_sorted = labels_flat[perm]
    grad = _lovasz_grad(gt_sorted).detach()
    return torch.dot(F.relu(errors_sorted), grad)


class MetricAlignedSegLoss(nn.Module):
    def __init__(
        self,
        bce_weight: float = 0.4,
        bce_pos_weight: float = 1.0,
        tversky_weight: float = 0.6,
        tversky_alpha: float = 0.45,
        tversky_beta: float = 0.55,
        tversky_smooth: float = 1.0,
        lovasz_weight: float = 0.0,
        lovasz_start_epoch: int = 5,
        reduction: str = "sample",
    ):
        super().__init__()
        if reduction not in ("batch", "sample"):
            raise ValueError(f"reduction must be 'batch' or 'sample', got {reduction}")
        self.bce_weight = float(bce_weight)
        self.bce_pos_weight = float(bce_pos_weight)
        self.tversky_weight = float(tversky_weight)
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.tversky_smooth = float(tversky_smooth)
        self.lovasz_weight = float(lovasz_weight)
        self.lovasz_start_epoch = int(lovasz_start_epoch)
        self.reduction = reduction
        self.current_epoch = 0
        self.last_parts = {}

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = int(epoch)

    @property
    def lovasz_active(self) -> bool:
        return bool(self.lovasz_weight > 0.0 and self.current_epoch >= self.lovasz_start_epoch)

    def _compute_bce(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        pos_w = torch.tensor(self.bce_pos_weight, dtype=torch.float32, device=logits.device)
        return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_w)

    def _compute_tversky(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        b = logits.shape[0]
        probs_flat = probs.reshape(b, -1)
        targets_flat = targets.reshape(b, -1)

        if self.reduction == "batch":
            tp = (probs_flat * targets_flat).sum()
            fp = (probs_flat * (1.0 - targets_flat)).sum()
            fn = ((1.0 - probs_flat) * targets_flat).sum()
            denom = tp + self.tversky_alpha * fp + self.tversky_beta * fn + self.tversky_smooth
            score = (tp + self.tversky_smooth) / denom.clamp(min=1e-7)
            return (1.0 - score).clamp(min=0.0)

        # sample (Per-Image) 模式：逐图等权，仅对含前景样本求均值，防止裁剪空 patch 梯度震荡
        tp = (probs_flat * targets_flat).sum(dim=1)
        fp = (probs_flat * (1.0 - targets_flat)).sum(dim=1)
        fn = ((1.0 - probs_flat) * targets_flat).sum(dim=1)
        denom = tp + self.tversky_alpha * fp + self.tversky_beta * fn + self.tversky_smooth
        loss_per_img = (1.0 - (tp + self.tversky_smooth) / denom.clamp(min=1e-7)).clamp(min=0.0)
        valid = targets_flat.sum(dim=1) > 0
        if valid.any():
            return loss_per_img[valid].mean()
        return logits.sum() * 0.0

    def _compute_lovasz(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.reduction == "batch":
            return _lovasz_hinge_flat(logits.reshape(-1), targets.reshape(-1))
        losses = [
            _lovasz_hinge_flat(logits[i].reshape(-1), targets[i].reshape(-1))
            for i in range(logits.shape[0])
        ]
        return torch.stack(losses).mean()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f32 = _extract_binary_logits(logits)
        if targets.ndim == 4 and targets.shape[1] == 1:
            targets_f32 = targets[:, 0].float()
        else:
            targets_f32 = targets.float()
        targets_f32 = (targets_f32 > 0.5).float()

        bce = self._compute_bce(logits_f32, targets_f32)
        tversky = self._compute_tversky(logits_f32, targets_f32)

        active_lovasz_w = (
            self.lovasz_weight
            if (self.lovasz_weight > 0.0 and self.current_epoch >= self.lovasz_start_epoch)
            else 0.0
        )
        if active_lovasz_w > 0.0:
            lovasz = self._compute_lovasz(logits_f32, targets_f32)
        else:
            lovasz = logits_f32.sum() * 0.0

        total = self.bce_weight * bce + self.tversky_weight * tversky + active_lovasz_w * lovasz
        self.last_parts = {
            "bce": float(bce.detach().item()),
            "tversky": float(tversky.detach().item()),
            "lovasz": float(lovasz.detach().item()),
            "lovasz_active_weight": float(active_lovasz_w),
            "total": float(total.detach().item()),
        }
        return total
