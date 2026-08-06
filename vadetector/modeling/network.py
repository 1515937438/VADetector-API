"""A checkpoint-compatible temporal anomaly network with a distinct architecture API.

The tensor operations intentionally retain the numerical path used by the bundled
checkpoint. Class names, responsibilities, device handling, and module layout are
new so the detector can evolve independently from the research prototype.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from vadetector.config import ModelConfig


class TemporalDistancePrior(nn.Module):
    """Learnable Gaussian-like bias based on temporal distance."""

    def __init__(self, scale: float, offset: float) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor([scale], dtype=torch.float32))
        self.offset = nn.Parameter(torch.tensor([offset], dtype=torch.float32))

    def forward(self, batch_size: int, sequence_length: int, device: torch.device) -> Tensor:
        positions = torch.arange(sequence_length, device=device, dtype=self.scale.dtype)
        distance = (positions[:, None] - positions[None, :]).abs()
        prior = torch.exp(-(self.scale * distance.square() - self.offset).abs())
        return prior.unsqueeze(0).expand(batch_size, -1, -1)


class DualPathContextMixer(nn.Module):
    """Fuse local temporal evidence with a compact global memory."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.attention_dim % config.attention_heads:
            raise ValueError("attention_dim must be divisible by attention_heads")

        self.heads = config.attention_heads
        self.key_dim = config.attention_dim
        self.value_dim = config.attention_dim
        self.memory_limit = config.global_memory_tokens
        self.normalize_context = config.signed_sqrt_normalization

        self.input_norm = nn.LayerNorm(config.feature_dim)
        self.query = nn.Linear(config.feature_dim, self.key_dim)
        self.key = nn.Linear(config.feature_dim, self.key_dim)
        self.value = nn.Linear(config.feature_dim, self.value_dim)
        self.output = nn.Linear(self.value_dim, config.feature_dim)

        self.path_mix_logit = nn.Parameter(torch.tensor(0.0))
        self.local_gate = nn.Linear(config.feature_dim, self.value_dim)
        self.memory_gate = nn.Linear(config.feature_dim, self.value_dim)
        self.score_scale = 1.0 / math.sqrt(self.key_dim // self.heads)

    def _split_heads(self, values: Tensor, width: int) -> Tensor:
        batch, steps, _ = values.shape
        return (
            values.reshape(batch, steps, self.heads, width // self.heads)
            .permute(2, 0, 1, 3)
            .contiguous()
        )

    def _gated(self, projection: nn.Linear, source: Tensor, values: Tensor) -> Tensor:
        gate = self._split_heads(torch.sigmoid(projection(source)), self.value_dim)
        return values * gate

    @staticmethod
    def _pool_memory(sequence: Tensor, token_count: int) -> Tensor:
        _, steps, _ = sequence.shape
        boundaries = torch.linspace(0, steps, token_count + 1, device=sequence.device).round().long()
        boundaries[0], boundaries[-1] = 0, steps
        chunks: list[Tensor] = []
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=False):
            left, right = int(start.item()), int(stop.item())
            if right <= left:
                right = min(steps, left + 1)
            chunks.append(sequence[:, left:right].mean(dim=1, keepdim=True))
        return torch.cat(chunks, dim=1)

    def forward(self, sequence: Tensor, local_mask: Tensor, distance_bias: Tensor) -> Tensor:
        batch, steps, _ = sequence.shape
        normalized = self.input_norm(sequence)
        self.key_dim // self.heads
        value_width = self.value_dim // self.heads

        query = self._split_heads(self.query(normalized), self.key_dim)
        key = self._split_heads(self.key(normalized), self.key_dim)
        value = self._split_heads(self.value(normalized), self.value_dim)

        local_scores = torch.matmul(query, key.transpose(-2, -1)) * self.score_scale
        local_scores = local_scores + distance_bias
        local_scores = local_scores.masked_fill(~local_mask, -1e9)
        local_values = torch.matmul(local_scores.softmax(dim=-1), value)
        local_values = self._gated(self.local_gate, normalized, local_values)

        memory_count = max(1, min(self.memory_limit, (steps + 15) // 16))
        memory = self._pool_memory(normalized, memory_count)
        memory_key = self._split_heads(self.key(memory), self.key_dim)
        memory_value = self._split_heads(self.value(memory), self.value_dim)
        memory_scores = torch.matmul(query, memory_key.transpose(-2, -1)) * self.score_scale
        global_values = torch.matmul(memory_scores.softmax(dim=-1), memory_value)
        global_values = self._gated(self.memory_gate, normalized, global_values)

        def merge_heads(values: Tensor) -> Tensor:
            return values.permute(1, 2, 0, 3).reshape(batch, steps, self.heads * value_width)

        mix = torch.sigmoid(self.path_mix_logit)
        context = mix * merge_heads(global_values) + (1.0 - mix) * merge_heads(local_values)
        if self.normalize_context:
            context = torch.sqrt(F.relu(context)) - torch.sqrt(F.relu(-context))
            # Explicit dim=1 preserves the bundled checkpoint's temporal normalization.
            context = F.normalize(context, dim=1)
        return self.output(context)


class TemporalFeatureEncoder(nn.Module):
    """Build local masks, mix context, and project frame snippets."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.local_window = config.local_window
        self.heads = config.attention_heads
        self.context = DualPathContextMixer(config)
        self.distance_prior = TemporalDistancePrior(config.distance_scale, config.distance_offset)
        self.residual_norm = nn.LayerNorm(config.feature_dim)
        self.feature_reducer = nn.Conv1d(config.feature_dim, config.feature_dim // 2, kernel_size=1)
        self.evidence_projector = nn.Conv1d(
            config.feature_dim // 2,
            config.projection_dim,
            kernel_size=1,
        )
        self.reducer_dropout = nn.Dropout(config.dropout)
        self.projector_dropout = nn.Dropout(config.dropout)

    def _local_mask(self, steps: int, batch_size: int, device: torch.device) -> Tensor:
        positions = torch.arange(steps, device=device)
        left = positions[:, None] - self.local_window // 2
        candidates = left + torch.arange(self.local_window, device=device)
        candidates = candidates.clamp(0, steps - 1)
        mask = torch.zeros((steps, steps), dtype=torch.bool, device=device)
        mask.scatter_(1, candidates, True)
        return mask.unsqueeze(0).unsqueeze(0).expand(self.heads, batch_size, -1, -1)

    def forward(self, sequence: Tensor, sequence_lengths: Tensor) -> tuple[Tensor, Tensor]:
        del sequence_lengths  # Kept in the public contract for variable-length batches.
        batch, steps, _ = sequence.shape
        mask = self._local_mask(steps, batch, sequence.device)
        prior = self.distance_prior(batch, steps, sequence.device)
        mixed = sequence + self.context(sequence, mask, prior)
        channels_first = self.residual_norm(mixed).transpose(1, 2)
        visual_features = self.reducer_dropout(F.gelu(self.feature_reducer(channels_first)))
        encoded = self.projector_dropout(F.gelu(self.evidence_projector(visual_features)))
        return encoded, visual_features


class AnomalyScoringNetwork(nn.Module):
    """Score each temporal snippet while retaining optional semantic evidence."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        self.encoder = TemporalFeatureEncoder(self.config)
        self.temporal_head = nn.Conv1d(
            self.config.projection_dim,
            1,
            self.config.classifier_kernel,
            padding=0,
        )
        self.contrastive_log_scale = nn.Parameter(
            torch.tensor(math.log(1.0 / self.config.temperature))
        )
        self.semantic_evidence_gain = nn.Parameter(torch.tensor(0.0))
        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Conv1d, nn.Linear)):
            nn.init.xavier_uniform_(module.weight)

    def forward(
        self,
        features: Tensor,
        sequence_lengths: Tensor,
        text_features: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        encoded, visual_features = self.encoder(features, sequence_lengths)
        padded = F.pad(encoded, (self.config.classifier_kernel - 1, 0))
        raw_scores = self.temporal_head(padded).transpose(1, 2)

        if text_features is not None:
            visual = visual_features.transpose(1, 2)
            visual = visual / (visual.norm(dim=-1, keepdim=True) + 1e-6)
            background = text_features[:, 0]
            foreground = text_features[:, 1]
            background = background / (background.norm(dim=-1, keepdim=True) + 1e-6)
            foreground = foreground / (foreground.norm(dim=-1, keepdim=True) + 1e-6)
            semantic_delta = (
                (visual * foreground.unsqueeze(1)).sum(dim=-1, keepdim=True)
                - (visual * background.unsqueeze(1)).sum(dim=-1, keepdim=True)
            )
            raw_scores = raw_scores + self.semantic_evidence_gain * semantic_delta

        return torch.sigmoid(raw_scores), visual_features
