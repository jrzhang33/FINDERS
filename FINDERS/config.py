from dataclasses import dataclass


@dataclass(frozen=True)
class FINDERSConfig:
    vocab_size: int = 32000
    hidden_size: int = 256
    num_heads: int = 8
    num_layers: int = 4
    feedforward_size: int = 1024
    num_slots: int = 8
    embedding_dim: int = 128
    behavior_length: int = 16
    query_length: int = 8
    answer_length: int = 8
    max_sequence_length: int = 256
    mask_token_id: int = 1
    pad_token_id: int = 0
    min_mask_rate: float = 0.15
    max_mask_rate: float = 0.85
    router_temperature: float = 1.0
    contrastive_temperature: float = 0.07
    dropout: float = 0.1
    lambda_semantic: float = 1.0
    lambda_modality: float = 0.2
    lambda_cross_modal: float = 0.2
    lambda_geometry: float = 0.05
    lora_rank: int = 64
    lora_alpha: int = 32

    def __post_init__(self):
        if self.vocab_size <= 2:
            raise ValueError("vocab_size must exceed reserved token count")
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        if self.num_slots < 2:
            raise ValueError("num_slots must include one CM and at least one MS slot")
        if self.behavior_length < 2:
            raise ValueError("behavior_length must be at least two")
        if not 0.0 < self.min_mask_rate <= self.max_mask_rate < 1.0:
            raise ValueError("mask rates must satisfy 0 < min <= max < 1")
        sequence_length = 6 * (self.behavior_length + self.num_slots)
        sequence_length += self.query_length + self.answer_length
        if sequence_length > self.max_sequence_length:
            raise ValueError("max_sequence_length is too small")
        if self.router_temperature <= 0.0 or self.contrastive_temperature <= 0.0:
            raise ValueError("temperatures must be positive")
