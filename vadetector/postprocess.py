"""Score smoothing and summary statistics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from torch import Tensor
from torch.nn import functional as F


def smooth_scores(scores: Tensor, mode: str, window: int) -> Tensor:
    """Apply the historical smoothing semantics using vectorized PyTorch ops."""

    if mode == "none":
        return scores
    if window <= 1:
        raise ValueError("smoothing window must be greater than one")
    if scores.ndim != 1:
        raise ValueError("scores must be a one-dimensional tensor")

    original_length = scores.numel()
    if mode == "fixed":
        padding = (-original_length) % window
        padded = F.pad(scores, (0, padding)) if padding else scores
        return padded.reshape(-1, window).mean(dim=1).repeat_interleave(window)
    if mode == "sliding":
        padded = F.pad(scores, (0, window - 1))
        return F.avg_pool1d(padded[None, None], kernel_size=window, stride=1).flatten()
    raise ValueError(f"Unknown smoothing mode: {mode}")


@dataclass(frozen=True, slots=True)
class ScoreSummary:
    maximum: float
    mean: float
    percentile_95: float
    abnormal_ratio: float
    peak_segment: int
    is_abnormal: bool


def summarize_scores(scores: np.ndarray, threshold: float) -> ScoreSummary:
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("scores must contain at least one value")
    peak = int(np.argmax(scores))
    maximum = float(scores[peak])
    return ScoreSummary(
        maximum=maximum,
        mean=float(np.mean(scores)),
        percentile_95=float(np.percentile(scores, 95)),
        abnormal_ratio=float(np.mean(scores > threshold)),
        peak_segment=peak,
        is_abnormal=maximum > threshold,
    )
