"""Optional auxiliary empty-image classification head (default off)."""
from __future__ import annotations
import torch
import torch.nn as nn


class AuxClsWrapper(nn.Module):
    """Wrap a segmentation model and add an image-level empty/non-empty head.

    forward() is unchanged (returns segmentation logits). forward_cls() pools the
    segmentation logits and predicts whether the image has any edited foreground.
    This is intentionally lightweight and only enabled by --aux_cls_head.
    """

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        self.cls_head = nn.Linear(1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x)

    def forward_cls(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.base(x)
        pooled = logits.float().mean(dim=(2, 3)).reshape(logits.shape[0], -1).mean(dim=1, keepdim=True)
        return self.cls_head(pooled).reshape(-1)
