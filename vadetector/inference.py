"""High-level feature inference that is independent from HTTP and video I/O."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from vadetector.config import InferenceConfig, ModelConfig
from vadetector.modeling.checkpoints import CheckpointReport, load_checkpoint
from vadetector.modeling.network import AnomalyScoringNetwork
from vadetector.postprocess import ScoreSummary, smooth_scores, summarize_scores


@dataclass(frozen=True, slots=True)
class Prediction:
    scores: np.ndarray
    summary: ScoreSummary


class AnomalyPredictor:
    """Own the model lifecycle and score validated I3D feature arrays."""

    def __init__(
        self,
        checkpoint: str | Path,
        device: str,
        model_config: ModelConfig | None = None,
        inference_config: InferenceConfig | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.model_config = model_config or ModelConfig()
        self.inference_config = inference_config or InferenceConfig()
        self.model = AnomalyScoringNetwork(self.model_config)
        self.checkpoint_report: CheckpointReport = load_checkpoint(
            self.model,
            checkpoint,
            map_location="cpu",
        )
        self.model.to(self.device).eval()

    def predict(
        self,
        features: np.ndarray,
        *,
        threshold: float | None = None,
    ) -> Prediction:
        array = np.asarray(features, dtype=np.float32)
        if array.ndim != 2:
            raise ValueError(f"Expected a 2D feature array, received shape {array.shape}")
        if array.shape[0] == 0:
            raise ValueError("Feature array is empty")
        if array.shape[1] != self.model_config.feature_dim:
            raise ValueError(
                f"Expected {self.model_config.feature_dim} features per segment, "
                f"received {array.shape[1]}"
            )
        if not np.isfinite(array).all():
            raise ValueError("Feature array contains NaN or infinite values")

        tensor = torch.from_numpy(array).unsqueeze(0).to(self.device)
        lengths = torch.tensor([array.shape[0]], device=self.device)
        with torch.inference_mode():
            probabilities, _ = self.model(tensor, lengths)
            raw_scores = probabilities.squeeze(0).squeeze(-1)
            processed = smooth_scores(
                raw_scores,
                self.inference_config.smoothing,
                self.inference_config.smoothing_window,
            )[: array.shape[0]]

        scores = processed.detach().cpu().numpy()
        decision_threshold = self.inference_config.threshold if threshold is None else threshold
        return Prediction(scores=scores, summary=summarize_scores(scores, decision_threshold))
