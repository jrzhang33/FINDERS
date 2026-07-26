import torch
import torch.nn.functional as F


def symmetric_contrastive_loss(
    left: torch.Tensor,
    right: torch.Tensor,
    temperature: float,
):
    logits = left @ right.transpose(0, 1) / temperature
    targets = torch.arange(left.shape[0], device=left.device)
    return 0.5 * (
        F.cross_entropy(logits, targets)
        + F.cross_entropy(logits.transpose(0, 1), targets)
    )


def slot_geometry_loss(slots: torch.Tensor):
    normalized = F.normalize(slots, dim=-1)
    gram = normalized @ normalized.transpose(-1, -2)
    identity = torch.eye(slots.shape[-2], device=slots.device, dtype=slots.dtype)
    return F.mse_loss(gram, identity.expand_as(gram))
