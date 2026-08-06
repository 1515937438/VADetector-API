"""End-to-end video detection orchestration with stage timing."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from vadetector.config import InferenceConfig, RuntimeConfig
from vadetector.features import I3DFeatureExtractor
from vadetector.inference import AnomalyPredictor, Prediction
from vadetector.rendering import render_detection_video

ProgressCallback = Callable[[str, int], None]


@dataclass(frozen=True, slots=True)
class DetectionTimings:
    feature_extraction_s: float
    inference_s: float
    rendering_s: float
    total_s: float


@dataclass(frozen=True, slots=True)
class DetectionResult:
    scores: np.ndarray
    prediction: Prediction
    feature_path: Path
    video_path: Path | None
    timings: DetectionTimings

    def to_api_dict(self, video_url: str | None) -> dict[str, object]:
        return {
            "num_segments": int(self.scores.size),
            "scores": self.scores.tolist(),
            "summary": asdict(self.prediction.summary),
            "timings": asdict(self.timings),
            "result_video": video_url,
        }


class DetectionPipeline:
    def __init__(
        self,
        extractor: I3DFeatureExtractor,
        predictor: AnomalyPredictor,
        runtime: RuntimeConfig,
        inference: InferenceConfig,
    ) -> None:
        self.extractor = extractor
        self.predictor = predictor
        self.runtime = runtime
        self.inference = inference

    def run(
        self,
        source: str | Path,
        job_id: str,
        *,
        render_video: bool,
        threshold: float,
        progress: ProgressCallback | None = None,
    ) -> DetectionResult:
        report = progress or (lambda _stage, _percent: None)
        started = time.perf_counter()

        report("extracting", 12)
        stage = time.perf_counter()
        features = self.extractor.extract(source)
        feature_time = time.perf_counter() - stage
        feature_path = self.runtime.feature_cache_dir / f"{job_id}.npy"
        np.save(feature_path, features, allow_pickle=False)

        report("scoring", 58)
        stage = time.perf_counter()
        prediction = self.predictor.predict(features, threshold=threshold)
        inference_time = time.perf_counter() - stage

        rendered_path: Path | None = None
        rendering_time = 0.0
        if render_video:
            report("rendering", 76)
            stage = time.perf_counter()
            rendered_path = self.runtime.output_dir / f"{job_id}.mp4"
            render_detection_video(
                source,
                rendered_path,
                prediction.scores,
                threshold=threshold,
                frames_per_segment=self.inference.frames_per_segment,
            )
            rendering_time = time.perf_counter() - stage

        report("finalizing", 96)
        return DetectionResult(
            scores=prediction.scores,
            prediction=prediction,
            feature_path=feature_path,
            video_path=rendered_path,
            timings=DetectionTimings(
                feature_extraction_s=round(feature_time, 3),
                inference_s=round(inference_time, 3),
                rendering_s=round(rendering_time, 3),
                total_s=round(time.perf_counter() - started, 3),
            ),
        )
