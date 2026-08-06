"""Lazy detector lifecycle and serialized GPU execution."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np

from vadetector.config import AppConfig, resolve_device
from vadetector.features import I3DFeatureExtractor
from vadetector.inference import AnomalyPredictor, Prediction
from vadetector.pipeline import DetectionPipeline, DetectionResult


class DetectorService:
    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self.config.runtime.ensure_directories()
        self.device = resolve_device(self.config.runtime.device)
        self._predictor: AnomalyPredictor | None = None
        self._extractor: I3DFeatureExtractor | None = None
        self._load_lock = threading.RLock()
        self._gpu_lock = threading.RLock()

    @property
    def predictor_loaded(self) -> bool:
        return self._predictor is not None

    @property
    def extractor_loaded(self) -> bool:
        return self._extractor is not None

    def _get_predictor(self) -> AnomalyPredictor:
        if self._predictor is None:
            with self._load_lock:
                if self._predictor is None:
                    self._predictor = AnomalyPredictor(
                        checkpoint=self.config.runtime.checkpoint,
                        device=self.device,
                        model_config=self.config.model,
                        inference_config=self.config.inference,
                    )
        return self._predictor

    def _get_extractor(self) -> I3DFeatureExtractor:
        if self._extractor is None:
            with self._load_lock:
                if self._extractor is None:
                    self._extractor = I3DFeatureExtractor(self.config.runtime, self.device)
        return self._extractor

    def detect_video(
        self,
        source: str | Path,
        job_id: str,
        *,
        render_video: bool,
        threshold: float,
        progress: Callable[[str, int], None] | None = None,
    ) -> DetectionResult:
        with self._gpu_lock:
            pipeline = DetectionPipeline(
                extractor=self._get_extractor(),
                predictor=self._get_predictor(),
                runtime=self.config.runtime,
                inference=self.config.inference,
            )
            return pipeline.run(
                source,
                job_id,
                render_video=render_video,
                threshold=threshold,
                progress=progress,
            )

    def detect_features(self, features: np.ndarray, threshold: float) -> Prediction:
        with self._gpu_lock:
            return self._get_predictor().predict(features, threshold=threshold)

    def health(self) -> dict[str, object]:
        checkpoint = self.config.runtime.checkpoint
        return {
            "status": "ready" if checkpoint.is_file() else "degraded",
            "device": self.device,
            "checkpoint": str(checkpoint),
            "checkpoint_available": checkpoint.is_file(),
            "predictor_loaded": self.predictor_loaded,
            "extractor_loaded": self.extractor_loaded,
        }

    def public_config(self) -> dict[str, object]:
        return {
            "model": {
                "feature_dim": self.config.model.feature_dim,
                "local_window": self.config.model.local_window,
                "global_memory_tokens": self.config.model.global_memory_tokens,
            },
            "inference": asdict(self.config.inference),
            "runtime": {
                "device": self.device,
                "max_upload_mb": self.config.runtime.max_upload_mb,
                "allowed_video_extensions": self.config.runtime.allowed_video_extensions,
            },
        }
