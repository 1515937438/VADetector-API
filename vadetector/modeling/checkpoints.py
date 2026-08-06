"""Safe loading and key translation for historical VADetector checkpoints."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from vadetector.errors import CheckpointCompatibilityError

_EXACT_KEYS = {
    "logit_scale": "contrastive_log_scale",
    "evi_scale": "semantic_evidence_gain",
}

_PREFIX_KEYS = (
    ("self_attention.self_attn.pre_ln.", "encoder.context.input_norm."),
    ("self_attention.self_attn.gate_local.", "encoder.context.local_gate."),
    ("self_attention.self_attn.gate_global.", "encoder.context.memory_gate."),
    ("self_attention.self_attn.q.", "encoder.context.query."),
    ("self_attention.self_attn.k.", "encoder.context.key."),
    ("self_attention.self_attn.v.", "encoder.context.value."),
    ("self_attention.self_attn.o.", "encoder.context.output."),
    ("self_attention.self_attn.alpha", "encoder.context.path_mix_logit"),
    ("self_attention.loc_adj.w", "encoder.distance_prior.scale"),
    ("self_attention.loc_adj.b", "encoder.distance_prior.offset"),
    ("self_attention.linear1.", "encoder.feature_reducer."),
    ("self_attention.linear2.", "encoder.evidence_projector."),
    ("self_attention.norm.", "encoder.residual_norm."),
    ("classifier.", "temporal_head."),
)


@dataclass(frozen=True, slots=True)
class CheckpointReport:
    path: Path
    source_format: str
    tensors_loaded: int


def _unwrap_state_dict(payload: object) -> Mapping[str, Tensor]:
    if not isinstance(payload, Mapping):
        raise CheckpointCompatibilityError("Checkpoint must contain a tensor mapping.")
    for candidate in ("state_dict", "model", "model_state_dict"):
        nested = payload.get(candidate)
        if isinstance(nested, Mapping):
            payload = nested
            break
    if not payload or not all(isinstance(key, str) for key in payload):
        raise CheckpointCompatibilityError("Checkpoint does not contain named parameters.")
    return payload  # type: ignore[return-value]


def translate_legacy_state_dict(state_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Translate legacy research-module names to the platform architecture."""

    translated: dict[str, Tensor] = {}
    for raw_key, value in state_dict.items():
        key = raw_key.removeprefix("module.")
        destination = _EXACT_KEYS.get(key)
        if destination is None:
            destination = key
            for old_prefix, new_prefix in _PREFIX_KEYS:
                if key.startswith(old_prefix):
                    destination = new_prefix + key[len(old_prefix) :]
                    break
        translated[destination] = value
    return translated


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> CheckpointReport:
    """Load weights without enabling arbitrary pickle object construction."""

    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise CheckpointCompatibilityError(f"Checkpoint not found: {path}")

    payload = torch.load(path, map_location=map_location, weights_only=True)
    state_dict = _unwrap_state_dict(payload)
    is_native = any(key.startswith("encoder.") for key in state_dict)
    compatible = dict(state_dict) if is_native else translate_legacy_state_dict(state_dict)
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing={sorted(missing)}")
        if unexpected:
            details.append(f"unexpected={sorted(unexpected)}")
        raise CheckpointCompatibilityError("Incompatible checkpoint: " + "; ".join(details))

    return CheckpointReport(
        path=path,
        source_format="native" if is_native else "legacy-v1",
        tensors_loaded=len(compatible),
    )
