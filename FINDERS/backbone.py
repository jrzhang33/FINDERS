import torch
from torch import nn

from .config import FINDERSConfig


class BidirectionalBackbone(nn.Module):
    def __init__(self, config: FINDERSConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
            padding_idx=config.pad_token_id,
        )
        self.position_embedding = nn.Embedding(
            config.max_sequence_length,
            config.hidden_size,
        )
        self.time_projection = nn.Sequential(
            nn.Linear(1, config.hidden_size),
            nn.SiLU(),
            nn.Linear(config.hidden_size, config.hidden_size),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_size,
            nhead=config.num_heads,
            dim_feedforward=config.feedforward_size,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=config.num_layers,
            norm=nn.LayerNorm(config.hidden_size),
            enable_nested_tensor=False,
        )
        self.output_bias = nn.Parameter(torch.zeros(config.vocab_size))

    def embed_tokens(self, token_ids: torch.Tensor):
        return self.token_embedding(token_ids)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        padding_mask: torch.Tensor,
        timestep: torch.Tensor,
    ):
        batch_size, sequence_length, _ = inputs_embeds.shape
        if sequence_length > self.config.max_sequence_length:
            raise ValueError("sequence exceeds max_sequence_length")
        positions = torch.arange(sequence_length, device=inputs_embeds.device)
        hidden = inputs_embeds + self.position_embedding(positions).unsqueeze(0)
        time_state = self.time_projection(timestep.reshape(batch_size, 1)).unsqueeze(1)
        hidden = hidden + time_state
        hidden = self.encoder(hidden, src_key_padding_mask=padding_mask)
        logits = torch.nn.functional.linear(
            hidden,
            self.token_embedding.weight,
            self.output_bias,
        )
        return hidden, logits
