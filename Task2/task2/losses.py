import torch
import torch.nn as nn
import torch.nn.functional as F


class SegmentationLoss(nn.Module):
    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        focal_weight: float = 0.25,
        channel_weights: tuple[float, float, float] = (1.0, 1.2, 1.0),
        focal_alpha: float = 0.8,
        focal_gamma: float = 2.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.register_buffer("channel_weights", torch.tensor(channel_weights).view(1, 3, 1, 1))
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.eps = eps

    def forward(self, logits, target, mask):
        mask = mask.expand_as(target)
        weights = self.channel_weights.to(logits.device)

        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        bce = (bce * mask * weights).sum() / ((mask * weights).sum() + self.eps)

        prob = torch.sigmoid(logits)
        dims = (0, 2, 3)
        intersection = (prob * target * mask).sum(dims)
        denominator = ((prob + target) * mask).sum(dims)
        dice = 1.0 - ((2.0 * intersection + self.eps) / (denominator + self.eps))
        dice = (dice * self.channel_weights.view(3).to(logits.device)).mean()

        ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        pt = torch.exp(-ce)
        focal = self.focal_alpha * (1 - pt).pow(self.focal_gamma) * ce
        focal = (focal * mask * weights).sum() / ((mask * weights).sum() + self.eps)

        return self.bce_weight * bce + self.dice_weight * dice + self.focal_weight * focal


def masked_dice_score(logits, target, mask, eps: float = 1e-6):
    prob = torch.sigmoid(logits)
    pred = (prob > 0.5).float()
    mask = mask.expand_as(target)
    dims = (0, 2, 3)
    intersection = (pred * target * mask).sum(dims)
    denominator = ((pred + target) * mask).sum(dims)
    return (2.0 * intersection + eps) / (denominator + eps)
