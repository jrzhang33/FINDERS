from dataclasses import dataclass
from typing import Dict, Optional

import torch

from .config import FINDERSConfig


MODALITIES = ("Bill", "SPM", "Tabular", "MiniPro", "Search", "App")


@dataclass
class BehaviorQABatch:
    behaviors: Dict[str, torch.Tensor]
    query: torch.Tensor
    answer: Optional[torch.Tensor]
    modality_mask: torch.Tensor

    def validate(self, config: FINDERSConfig, require_answer: bool = True):
        if set(self.behaviors) != set(MODALITIES):
            raise ValueError("behaviors must contain exactly the six declared modalities")
        if self.query.ndim != 2:
            raise ValueError("query must be a rank-two token tensor")
        batch_size = self.query.shape[0]
        if self.query.shape != (batch_size, config.query_length):
            raise ValueError("query shape does not match config")
        if require_answer and self.answer is None:
            raise ValueError("answer is required for training")
        if self.answer is not None:
            if self.answer.ndim != 2:
                raise ValueError("answer must be a rank-two token tensor")
            if self.answer.shape != (batch_size, config.answer_length):
                raise ValueError("answer shape does not match config")
        if self.modality_mask.shape != (batch_size, len(MODALITIES)):
            raise ValueError("modality_mask shape is invalid")
        if self.modality_mask.dtype != torch.bool:
            raise ValueError("modality_mask must be boolean")
        if not torch.all(self.modality_mask.any(dim=1)):
            raise ValueError("each example must include at least one modality")
        tensors = [self.query]
        if self.answer is not None:
            tensors.append(self.answer)
        for modality in MODALITIES:
            tensor = self.behaviors[modality]
            if tensor.shape != (batch_size, config.behavior_length):
                raise ValueError(f"{modality} shape does not match config")
            tensors.append(tensor)
        for tensor in tensors:
            if tensor.dtype != torch.long:
                raise ValueError("token tensors must use torch.long")
            if tensor.numel() and (tensor.min().item() < 0 or tensor.max().item() >= config.vocab_size):
                raise ValueError("token id is outside the configured vocabulary")

    def to(self, device: torch.device):
        return BehaviorQABatch(
            behaviors={name: value.to(device) for name, value in self.behaviors.items()},
            query=self.query.to(device),
            answer=None if self.answer is None else self.answer.to(device),
            modality_mask=self.modality_mask.to(device),
        )


def make_synthetic_batch(
    config: FINDERSConfig,
    batch_size: int = 4,
    seed: int = 0,
    missing_probability: float = 0.0,
):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not 0.0 <= missing_probability < 1.0:
        raise ValueError("missing_probability must be in [0, 1)")
    generator = torch.Generator().manual_seed(seed)
    behaviors = {
        modality: torch.randint(
            2,
            config.vocab_size,
            (batch_size, config.behavior_length),
            generator=generator,
        )
        for modality in MODALITIES
    }
    query = torch.randint(
        2,
        config.vocab_size,
        (batch_size, config.query_length),
        generator=generator,
    )
    answer = torch.randint(
        2,
        config.vocab_size,
        (batch_size, config.answer_length),
        generator=generator,
    )
    modality_mask = torch.rand(
        (batch_size, len(MODALITIES)),
        generator=generator,
    ) >= missing_probability
    empty_rows = ~modality_mask.any(dim=1)
    modality_mask[empty_rows, 0] = True
    batch = BehaviorQABatch(
        behaviors=behaviors,
        query=query,
        answer=answer,
        modality_mask=modality_mask,
    )
    batch.validate(config)
    return batch
