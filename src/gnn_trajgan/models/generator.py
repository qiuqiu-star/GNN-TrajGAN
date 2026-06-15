from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SparseTrajectoryDistribution:
    """Differentiable sparse representation of an autoregressive trajectory."""

    candidate_ids: torch.Tensor       # [B, T, K]
    candidate_mask: torch.Tensor      # [B, T, K]
    candidate_probs: torch.Tensor     # [B, T, K]
    hard_ids: torch.Tensor            # [B, T]


class TrajectoryGenerator(nn.Module):
    """GAT/LSTM generator with topology attention and candidate masked softmax.

    Only valid outgoing road segments are scored, so every generated transition
    is an edge in the road-segment graph. This is both more memory-efficient and
    easier to audit than a dense |V|-way softmax followed by masking.
    """

    def __init__(
        self,
        num_segments: int,
        seg_emb_dim: int,
        time_emb_dim: int,
        day_emb_dim: int,
        road_emb_dim: int,
        hidden_dim: int,
        num_layers: int,
        neighbor_ids: torch.Tensor,
        neighbor_mask: torch.Tensor,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.num_segments = int(num_segments)
        self.road_emb_dim = int(road_emb_dim)
        self.use_attention = bool(use_attention)
        self.register_buffer("neighbor_ids", neighbor_ids)
        self.register_buffer("neighbor_mask", neighbor_mask)

        self.segment_embedding = nn.Embedding(num_segments, seg_emb_dim)
        self.hour_embedding = nn.Embedding(24, time_emb_dim)
        self.day_embedding = nn.Embedding(7, day_emb_dim)
        self.lstm = nn.LSTM(
            seg_emb_dim + time_emb_dim + day_emb_dim + road_emb_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.attention_hidden = nn.Linear(hidden_dim, road_emb_dim, bias=False)
        self.attention_road = nn.Linear(road_emb_dim, road_emb_dim, bias=False)
        self.attention_score = nn.Linear(road_emb_dim, 1, bias=False)
        self.output_hidden = nn.Linear(hidden_dim, road_emb_dim, bias=False)
        self.output_context = nn.Linear(road_emb_dim, road_emb_dim, bias=False)
        self.output_candidate = nn.Linear(road_emb_dim, road_emb_dim, bias=False)
        self.output_score = nn.Linear(road_emb_dim, 1, bias=True)

    def _candidates(self, current_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.neighbor_ids[current_ids], self.neighbor_mask[current_ids]

    def _context(
        self,
        hidden: torch.Tensor,
        candidate_ids: torch.Tensor,
        candidate_mask: torch.Tensor,
        road_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        candidate_embeddings = road_embeddings[candidate_ids]
        if self.use_attention:
            scores = self.attention_score(
                torch.tanh(
                    self.attention_hidden(hidden).unsqueeze(-2)
                    + self.attention_road(candidate_embeddings)
                )
            ).squeeze(-1)
            scores = scores.masked_fill(~candidate_mask, torch.finfo(scores.dtype).min)
            weights = torch.softmax(scores, dim=-1)
        else:
            weights = candidate_mask.to(hidden.dtype)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return torch.sum(weights.unsqueeze(-1) * candidate_embeddings, dim=-2)

    def _candidate_logits(
        self,
        hidden: torch.Tensor,
        context: torch.Tensor,
        candidate_ids: torch.Tensor,
        candidate_mask: torch.Tensor,
        road_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        candidate_embeddings = road_embeddings[candidate_ids]
        scores = self.output_score(
            torch.tanh(
                self.output_hidden(hidden).unsqueeze(-2)
                + self.output_context(context).unsqueeze(-2)
                + self.output_candidate(candidate_embeddings)
            )
        ).squeeze(-1)
        return scores.masked_fill(~candidate_mask, torch.finfo(scores.dtype).min)

    def teacher_forced_candidate_logits(
        self,
        segment_ids: torch.Tensor,
        hour_ids: torch.Tensor,
        day_ids: torch.Tensor,
        road_embeddings: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inputs = torch.cat(
            [
                self.segment_embedding(segment_ids),
                self.hour_embedding(hour_ids),
                self.day_embedding(day_ids),
                road_embeddings[segment_ids],
            ],
            dim=-1,
        )
        hidden, _ = self.lstm(inputs)
        candidate_ids, candidate_mask = self._candidates(segment_ids)
        context = self._context(hidden, candidate_ids, candidate_mask, road_embeddings)
        logits = self._candidate_logits(hidden, context, candidate_ids, candidate_mask, road_embeddings)
        return logits, candidate_ids, candidate_mask

    @staticmethod
    def _singleton_start(start_ids: torch.Tensor, width: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = start_ids.size(0)
        ids = start_ids[:, None].expand(batch, width).clone()
        mask = torch.zeros(batch, width, dtype=torch.bool, device=start_ids.device)
        mask[:, 0] = True
        probs = torch.zeros(batch, width, dtype=torch.float32, device=start_ids.device)
        probs[:, 0] = 1.0
        return ids, mask, probs

    def generate_soft(
        self,
        start_ids: torch.Tensor,
        hour_sequence: torch.Tensor,
        day_sequence: torch.Tensor,
        road_embeddings: torch.Tensor,
        sequence_length: int,
        tau: float = 0.8,
    ) -> SparseTrajectoryDistribution:
        if hour_sequence.size(1) < sequence_length or day_sequence.size(1) < sequence_length:
            raise ValueError("Temporal sequences are shorter than requested generation length")
        width = self.neighbor_ids.size(1)
        start_ids_sparse, start_mask, start_probs = self._singleton_start(start_ids, width)
        ids_steps = [start_ids_sparse]
        mask_steps = [start_mask]
        probs_steps = [start_probs]
        hard_steps = [start_ids]

        current_ids = start_ids
        input_segment = self.segment_embedding(start_ids)
        input_road = road_embeddings[start_ids]
        state = None
        for step in range(sequence_length - 1):
            model_input = torch.cat(
                [
                    input_segment,
                    self.hour_embedding(hour_sequence[:, step]),
                    self.day_embedding(day_sequence[:, step]),
                    input_road,
                ],
                dim=-1,
            ).unsqueeze(1)
            output, state = self.lstm(model_input, state)
            hidden = output.squeeze(1)
            candidate_ids, candidate_mask = self._candidates(current_ids)
            context = self._context(hidden, candidate_ids, candidate_mask, road_embeddings)
            logits = self._candidate_logits(hidden, context, candidate_ids, candidate_mask, road_embeddings)
            candidate_probs = F.gumbel_softmax(logits, tau=tau, hard=True, dim=-1)
            selected = candidate_probs.argmax(dim=-1, keepdim=True)
            next_ids = candidate_ids.gather(1, selected).squeeze(1)

            candidate_segment = self.segment_embedding(candidate_ids)
            expected_segment = torch.sum(candidate_probs.unsqueeze(-1) * candidate_segment, dim=1)
            hard_segment = self.segment_embedding(next_ids)
            input_segment = expected_segment + (hard_segment - expected_segment).detach()

            candidate_road = road_embeddings[candidate_ids]
            expected_road = torch.sum(candidate_probs.unsqueeze(-1) * candidate_road, dim=1)
            hard_road = road_embeddings[next_ids]
            input_road = expected_road + (hard_road - expected_road).detach()

            current_ids = next_ids
            ids_steps.append(candidate_ids)
            mask_steps.append(candidate_mask)
            probs_steps.append(candidate_probs)
            hard_steps.append(next_ids)

        return SparseTrajectoryDistribution(
            candidate_ids=torch.stack(ids_steps, dim=1),
            candidate_mask=torch.stack(mask_steps, dim=1),
            candidate_probs=torch.stack(probs_steps, dim=1),
            hard_ids=torch.stack(hard_steps, dim=1),
        )

    @torch.no_grad()
    def generate_hard(
        self,
        start_ids: torch.Tensor,
        hour_sequence: torch.Tensor,
        day_sequence: torch.Tensor,
        road_embeddings: torch.Tensor,
        sequence_length: int,
        sample: bool = True,
    ) -> torch.Tensor:
        current_ids = start_ids
        result = [current_ids]
        state = None
        for step in range(sequence_length - 1):
            model_input = torch.cat(
                [
                    self.segment_embedding(current_ids),
                    self.hour_embedding(hour_sequence[:, step]),
                    self.day_embedding(day_sequence[:, step]),
                    road_embeddings[current_ids],
                ],
                dim=-1,
            ).unsqueeze(1)
            output, state = self.lstm(model_input, state)
            hidden = output.squeeze(1)
            candidate_ids, candidate_mask = self._candidates(current_ids)
            context = self._context(hidden, candidate_ids, candidate_mask, road_embeddings)
            logits = self._candidate_logits(hidden, context, candidate_ids, candidate_mask, road_embeddings)
            probabilities = torch.softmax(logits, dim=-1)
            position = (
                torch.multinomial(probabilities, 1)
                if sample
                else probabilities.argmax(dim=-1, keepdim=True)
            )
            current_ids = candidate_ids.gather(1, position).squeeze(1)
            result.append(current_ids)
        return torch.stack(result, dim=1)
