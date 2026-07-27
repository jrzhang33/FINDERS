from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn.functional as F
from torch import nn

from .backbone import BidirectionalBackbone
from .config import FINDERSConfig
from .data import BehaviorQABatch, MODALITIES
from .losses import slot_geometry_loss, symmetric_contrastive_loss


@dataclass
class Stage1Corruption:
    noisy_behaviors: Dict[str, torch.Tensor]
    behavior_masks: Dict[str, torch.Tensor]
    answer_input: torch.Tensor
    timestep: torch.Tensor


@dataclass
class SequenceBuild:
    base_embeddings: torch.Tensor
    padding_mask: torch.Tensor
    behavior_positions: Dict[str, torch.Tensor]
    slot_positions: torch.Tensor
    query_positions: torch.Tensor
    answer_positions: torch.Tensor


@dataclass
class Stage1Output:
    loss: torch.Tensor
    losses: Dict[str, torch.Tensor]
    corruption: Stage1Corruption


@dataclass
class Stage2Build:
    base_embeddings: torch.Tensor
    routed_residual: torch.Tensor
    padding_mask: torch.Tensor
    gates: torch.Tensor
    query_positions: torch.Tensor


@dataclass
class Stage2Output:
    embedding: torch.Tensor
    answer_embedding: torch.Tensor
    gates: torch.Tensor
    gamma: torch.Tensor
    base_embeddings: torch.Tensor
    routed_embeddings: torch.Tensor
    loss: torch.Tensor


class FINDERS(nn.Module):
    def __init__(self, config: FINDERSConfig):
        super().__init__()
        self.config = config
        self.backbone = BidirectionalBackbone(config)
        self.modality_encoders = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(config.hidden_size),
                    nn.Linear(config.hidden_size, config.hidden_size),
                )
                for _ in MODALITIES
            ]
        )
        self.slots = nn.Parameter(
            torch.empty(len(MODALITIES), config.num_slots, config.hidden_size)
        )
        nn.init.normal_(self.slots, std=0.02)
        self.slot_reconstruction = nn.MultiheadAttention(
            config.hidden_size,
            config.num_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.router = nn.Sequential(
            nn.Linear(config.hidden_size * 3, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, 1),
        )
        self.gamma = nn.Parameter(torch.zeros(()))
        self.user_projection = nn.Linear(config.hidden_size, config.embedding_dim)
        self.answer_projection = nn.Linear(config.hidden_size, config.embedding_dim)

    def corrupt_stage1(self, batch: BehaviorQABatch, seed: int = 0):
        batch.validate(self.config)
        device = batch.query.device
        generator = torch.Generator(device=device).manual_seed(seed)
        batch_size = batch.query.shape[0]
        timestep = torch.rand(batch_size, device=device, generator=generator)
        rate = self.config.min_mask_rate
        rate = rate + timestep * (self.config.max_mask_rate - rate)
        counts = torch.round(rate * self.config.behavior_length).long()
        counts = counts.clamp(1, self.config.behavior_length - 1)
        noisy_behaviors = {}
        behavior_masks = {}
        for modality_index, modality in enumerate(MODALITIES):
            mask = torch.zeros_like(batch.behaviors[modality], dtype=torch.bool)
            for row in range(batch_size):
                if batch.modality_mask[row, modality_index]:
                    order = torch.randperm(
                        self.config.behavior_length,
                        device=device,
                        generator=generator,
                    )
                    mask_count = int(counts[row].item())
                    mask[row, order[:mask_count]] = True
            noisy = batch.behaviors[modality].clone()
            noisy[mask] = self.config.mask_token_id
            noisy_behaviors[modality] = noisy
            behavior_masks[modality] = mask
        answer_input = torch.full_like(batch.answer, self.config.mask_token_id)
        return Stage1Corruption(
            noisy_behaviors=noisy_behaviors,
            behavior_masks=behavior_masks,
            answer_input=answer_input,
            timestep=timestep,
        )

    def _build_sequence(
        self,
        batch: BehaviorQABatch,
        behaviors: Dict[str, torch.Tensor],
        answer_input: torch.Tensor = None,
    ):
        embeddings = []
        padding_parts = []
        behavior_positions = {}
        slot_positions = []
        offset = 0
        batch_size = batch.query.shape[0]
        for modality_index, modality in enumerate(MODALITIES):
            behavior_embedding = self.modality_encoders[modality_index](
                self.backbone.embed_tokens(behaviors[modality])
            )
            embeddings.append(behavior_embedding)
            present = batch.modality_mask[:, modality_index]
            padding_parts.append(
                (~present).unsqueeze(1).expand(batch_size, self.config.behavior_length)
            )
            behavior_positions[modality] = torch.arange(
                offset,
                offset + self.config.behavior_length,
                device=batch.query.device,
            )
            offset += self.config.behavior_length
            slot_embedding = self.slots[modality_index].unsqueeze(0).expand(batch_size, -1, -1)
            embeddings.append(slot_embedding)
            padding_parts.append(
                (~present).unsqueeze(1).expand(batch_size, self.config.num_slots)
            )
            slot_positions.append(
                torch.arange(
                    offset,
                    offset + self.config.num_slots,
                    device=batch.query.device,
                )
            )
            offset += self.config.num_slots
        query_embedding = self.backbone.embed_tokens(batch.query)
        embeddings.append(query_embedding)
        padding_parts.append(
            torch.zeros(
                batch_size,
                self.config.query_length,
                dtype=torch.bool,
                device=batch.query.device,
            )
        )
        query_positions = torch.arange(
            offset,
            offset + self.config.query_length,
            device=batch.query.device,
        )
        offset += self.config.query_length
        if answer_input is None:
            answer_positions = torch.empty(0, dtype=torch.long, device=batch.query.device)
        else:
            embeddings.append(self.backbone.embed_tokens(answer_input))
            padding_parts.append(
                torch.zeros(
                    batch_size,
                    self.config.answer_length,
                    dtype=torch.bool,
                    device=batch.query.device,
                )
            )
            answer_positions = torch.arange(
                offset,
                offset + self.config.answer_length,
                device=batch.query.device,
            )
        return SequenceBuild(
            base_embeddings=torch.cat(embeddings, dim=1),
            padding_mask=torch.cat(padding_parts, dim=1),
            behavior_positions=behavior_positions,
            slot_positions=torch.stack(slot_positions),
            query_positions=query_positions,
            answer_positions=answer_positions,
        )

    def stage1(
        self,
        batch: BehaviorQABatch,
        seed: int = 0,
        slot_weight: float = 1.0,
    ):
        if not 0.0 <= slot_weight <= 1.0:
            raise ValueError("slot_weight must be in [0, 1]")
        corruption = self.corrupt_stage1(batch, seed)
        built = self._build_sequence(
            batch,
            corruption.noisy_behaviors,
            corruption.answer_input,
        )
        hidden, logits = self.backbone(
            built.base_embeddings,
            built.padding_mask,
            corruption.timestep,
        )
        behavior_terms = []
        modality_terms = []
        geometry_terms = []
        cross_modal_states = []
        cross_modal_weights = []
        for modality_index, modality in enumerate(MODALITIES):
            positions = built.behavior_positions[modality]
            mask = corruption.behavior_masks[modality]
            targets = batch.behaviors[modality]
            present = batch.modality_mask[:, modality_index]
            if present.any():
                behavior_terms.append(
                    F.cross_entropy(logits[:, positions][mask], targets[mask])
                )
                behavior_states = hidden[present][:, positions]
                slot_states = hidden[present][:, built.slot_positions[modality_index]]
                reconstructed, _ = self.slot_reconstruction(
                    behavior_states,
                    slot_states[:, 1:],
                    slot_states[:, 1:],
                    need_weights=False,
                )
                modality_terms.append(F.mse_loss(reconstructed, behavior_states.detach()))
                geometry_terms.append(slot_geometry_loss(slot_states))
            cross_modal_states.append(
                hidden[:, built.slot_positions[modality_index, 0]]
            )
            cross_modal_weights.append(present.to(hidden.dtype))
        behavior_loss = torch.stack(behavior_terms).mean()
        answer_logits = logits[:, built.answer_positions]
        answer_loss = F.cross_entropy(
            answer_logits.reshape(-1, self.config.vocab_size),
            batch.answer.reshape(-1),
        )
        modality_loss = torch.stack(modality_terms).mean()
        geometry_loss = torch.stack(geometry_terms).mean()
        cm_states = torch.stack(cross_modal_states, dim=1)
        cm_weights = torch.stack(cross_modal_weights, dim=1).unsqueeze(-1)
        cm_state = (cm_states * cm_weights).sum(dim=1) / cm_weights.sum(dim=1)
        answer_state = hidden[:, built.answer_positions].mean(dim=1).detach()
        cross_modal_loss = (1.0 - F.cosine_similarity(cm_state, answer_state)).mean()
        reconstruction_loss = behavior_loss + self.config.lambda_semantic * answer_loss
        loss = reconstruction_loss
        slot_loss = self.config.lambda_modality * modality_loss
        slot_loss = slot_loss + self.config.lambda_cross_modal * cross_modal_loss
        slot_loss = slot_loss + self.config.lambda_geometry * geometry_loss
        loss = loss + slot_weight * slot_loss
        losses = {
            "behavior_reconstruction": behavior_loss,
            "answer_reconstruction": answer_loss,
            "modality_specific": modality_loss,
            "cross_modal": cross_modal_loss,
            "geometry": geometry_loss,
        }
        return Stage1Output(loss=loss, losses=losses, corruption=corruption)

    def build_stage2(self, batch: BehaviorQABatch):
        batch.validate(self.config, require_answer=False)
        built = self._build_sequence(batch, batch.behaviors)
        query_context = self.backbone.embed_tokens(batch.query).mean(dim=1)
        gates = []
        residual_parts = []
        batch_size = batch.query.shape[0]
        for modality_index, modality in enumerate(MODALITIES):
            behavior_embedding = self.modality_encoders[modality_index](
                self.backbone.embed_tokens(batch.behaviors[modality])
            )
            behavior_context = behavior_embedding.mean(dim=1)
            slot_embedding = self.slots[modality_index].unsqueeze(0).expand(batch_size, -1, -1)
            router_input = torch.cat(
                [
                    behavior_context.unsqueeze(1).expand(-1, self.config.num_slots, -1),
                    slot_embedding,
                    query_context.unsqueeze(1).expand(-1, self.config.num_slots, -1),
                ],
                dim=-1,
            )
            modality_gates = torch.sigmoid(
                self.router(router_input).squeeze(-1) / self.config.router_temperature
            )
            modality_gates = modality_gates * batch.modality_mask[:, modality_index].unsqueeze(1)
            gates.append(modality_gates)
            residual_parts.append(torch.zeros_like(behavior_embedding))
            residual_parts.append(modality_gates.unsqueeze(-1) * slot_embedding)
        residual_parts.append(torch.zeros_like(self.backbone.embed_tokens(batch.query)))
        return Stage2Build(
            base_embeddings=built.base_embeddings,
            routed_residual=torch.cat(residual_parts, dim=1),
            padding_mask=built.padding_mask,
            gates=torch.stack(gates, dim=1),
            query_positions=built.query_positions,
        )

    def _encode_stage2(self, batch: BehaviorQABatch, use_router: bool):
        built = self.build_stage2(batch)
        gamma = self.gamma.clamp_min(0.0) if use_router else self.gamma.new_zeros(())
        routed_embeddings = built.base_embeddings + gamma * built.routed_residual
        timestep = torch.zeros(batch.query.shape[0], device=batch.query.device)
        hidden, _ = self.backbone(routed_embeddings, built.padding_mask, timestep)
        query_state = hidden[:, built.query_positions].mean(dim=1)
        embedding = F.normalize(self.user_projection(query_state), dim=-1)
        return embedding, built, routed_embeddings, gamma

    def encode(self, batch: BehaviorQABatch, use_router: bool = False):
        embedding, _, _, _ = self._encode_stage2(batch, use_router)
        return embedding

    def stage2(self, batch: BehaviorQABatch):
        batch.validate(self.config, require_answer=True)
        embedding, built, routed_embeddings, gamma = self._encode_stage2(
            batch,
            use_router=True,
        )
        answer_state = self.backbone.embed_tokens(batch.answer).mean(dim=1)
        answer_embedding = F.normalize(self.answer_projection(answer_state), dim=-1)
        loss = symmetric_contrastive_loss(
            embedding,
            answer_embedding,
            self.config.contrastive_temperature,
        )
        return Stage2Output(
            embedding=embedding,
            answer_embedding=answer_embedding,
            gates=built.gates,
            gamma=gamma,
            base_embeddings=built.base_embeddings,
            routed_embeddings=routed_embeddings,
            loss=loss,
        )

    def project_parameters(self):
        with torch.no_grad():
            self.gamma.clamp_(min=0.0)

    def forward(
        self,
        batch: BehaviorQABatch,
        stage: str,
        seed: int = 0,
        slot_weight: float = 1.0,
    ):
        if stage == "stage1":
            return self.stage1(batch, seed, slot_weight)
        if stage == "stage2":
            return self.stage2(batch)
        raise ValueError("stage must be stage1 or stage2")
