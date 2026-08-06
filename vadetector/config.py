"""Typed configuration for the detector, API, and runtime services."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Architecture settings matching the bundled ShanghaiTech checkpoint."""

    feature_dim: int = 1024
    attention_dim: int = 128
    projection_dim: int = 300
    attention_heads: int = 1
    local_window: int = 5
    classifier_kernel: int = 3
    distance_scale: float = 0.08
    distance_offset: float = 0.1
    dropout: float = 0.1
    temperature: float = 0.2
    global_memory_tokens: int = 32
    signed_sqrt_normalization: bool = True


@dataclass(frozen=True, slots=True)
class InferenceConfig:
    """Post-processing and decision settings."""

    smoothing: Literal["none", "fixed", "sliding"] = "sliding"
    smoothing_window: int = 3
    threshold: float = 0.5
    frames_per_segment: int = 16


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    """ShanghaiTech feature dataset paths and training defaults."""

    name: str = "shanghai-tech"
    feature_root: Path = PROJECT_ROOT / "SHTech-i3d"
    train_list: Path = PROJECT_ROOT / "list" / "sh" / "train.list"
    test_list: Path = PROJECT_ROOT / "list" / "sh" / "test.list"
    prompt_features: Path = PROJECT_ROOT / "list" / "sh" / "sh-prompt.npy"
    anomaly_labels: Path = PROJECT_ROOT / "list" / "sh" / "relabel.list"
    ground_truth: Path = PROJECT_ROOT / "list" / "sh" / "sh-gt.npy"
    batch_size: int = 128
    test_batch_size: int = 10
    max_sequence_length: int = 200
    epochs: int = 50
    learning_rate: float = 5e-4
    semantic_loss_weight: float = 9.0
    seed: int = 0


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """Filesystem, device, and API limits for a detector process."""

    checkpoint: Path = PROJECT_ROOT / "ckpt" / "SH__9774.pkl"
    device: str = "auto"
    workspace: Path = PROJECT_ROOT / ".runtime"
    upload_dir: Path = PROJECT_ROOT / ".runtime" / "uploads"
    output_dir: Path = PROJECT_ROOT / ".runtime" / "outputs"
    feature_cache_dir: Path = PROJECT_ROOT / ".runtime" / "features"
    temp_dir: Path = PROJECT_ROOT / ".runtime" / "tmp"
    max_upload_mb: int = 512
    keep_uploads: bool = False
    allowed_video_extensions: tuple[str, ...] = (
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
        ".webm",
    )

    @classmethod
    def from_environment(cls) -> RuntimeConfig:
        workspace = Path(os.getenv("VADETECTOR_WORKSPACE", PROJECT_ROOT / ".runtime")).expanduser()
        return cls(
            checkpoint=Path(
                os.getenv("VADETECTOR_CHECKPOINT", PROJECT_ROOT / "ckpt" / "SH__9774.pkl")
            ).expanduser(),
            device=os.getenv("VADETECTOR_DEVICE", "auto"),
            workspace=workspace,
            upload_dir=workspace / "uploads",
            output_dir=workspace / "outputs",
            feature_cache_dir=workspace / "features",
            temp_dir=workspace / "tmp",
            max_upload_mb=int(os.getenv("VADETECTOR_MAX_UPLOAD_MB", "512")),
            keep_uploads=_env_bool("VADETECTOR_KEEP_UPLOADS", False),
        )

    def ensure_directories(self) -> None:
        for directory in (
            self.workspace,
            self.upload_dir,
            self.output_dir,
            self.feature_cache_dir,
            self.temp_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True, slots=True)
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig.from_environment)


def resolve_device(requested: str) -> str:
    """Resolve ``auto`` without importing torch during configuration parsing."""

    if requested != "auto":
        return requested

    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
