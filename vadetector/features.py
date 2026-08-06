"""Lazy, validated access to the vendored I3D feature extractor."""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vadetector.config import PROJECT_ROOT, RuntimeConfig
from vadetector.errors import FeatureExtractionError, InvalidMediaError

_CWD_LOCK = threading.RLock()


@contextmanager
def _project_working_directory() -> Iterator[None]:
    """Protect legacy extractor weight paths that are relative to the repo root."""

    with _CWD_LOCK:
        previous = Path.cwd()
        os.chdir(PROJECT_ROOT)
        try:
            yield
        finally:
            os.chdir(previous)


class I3DFeatureExtractor:
    """Extract one 1024-dimensional RGB feature per 16-frame segment."""

    def __init__(self, runtime: RuntimeConfig, device: str) -> None:
        self.runtime = runtime
        self.device = device
        rgb_weights = PROJECT_ROOT / "video_features" / "models" / "i3d" / "checkpoints" / "i3d_rgb.pt"
        if not rgb_weights.is_file():
            raise FeatureExtractionError(f"I3D RGB weights not found: {rgb_weights}")

        from video_features.models.i3d.extract_i3d import ExtractI3D

        options = SimpleNamespace(
            feature_type="i3d",
            streams="rgb",
            flow_type=None,
            device=device,
            on_extraction="print",
            output_path=str(runtime.feature_cache_dir),
            tmp_path=str(runtime.temp_dir),
            keep_tmp_files=False,
            extraction_fps=None,
            stack_size=16,
            step_size=16,
            show_pred=False,
        )
        with _project_working_directory():
            self._extractor = ExtractI3D(options)

    def extract(self, video_path: str | Path) -> np.ndarray:
        path = Path(video_path).resolve()
        if not path.is_file():
            raise InvalidMediaError(f"Video not found: {path}")
        with _project_working_directory():
            feature_map = self._extractor.extract(str(path))
        features = np.asarray(feature_map.get("rgb"), dtype=np.float32)
        if features.ndim != 2 or features.shape[0] == 0:
            raise FeatureExtractionError(
                "No I3D segments were produced. The video may be unreadable or shorter than 17 frames."
            )
        if features.shape[1] != 1024:
            raise FeatureExtractionError(f"Unexpected I3D feature shape: {features.shape}")
        return features
