"""Reproducible ShanghaiTech training and evaluation utilities.

This module keeps the detector's established objective while replacing global
CUDA calls, wildcard imports, and mutable module-level configuration.
"""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from vadetector.config import AppConfig, DatasetConfig, resolve_device
from vadetector.modeling.network import AnomalyScoringNetwork

ANOMALY_CLASSES = {
    "cycling": 1,
    "chasing": 2,
    "handcart": 3,
    "fighting": 4,
    "skateboarding": 5,
    "vehicle": 6,
    "running": 7,
    "jumping": 8,
    "wandering": 9,
    "lifting": 10,
    "robbery": 11,
    "climbing_over": 12,
    "throwing": 13,
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def resample_or_pad(features: np.ndarray, length: int) -> np.ndarray:
    if len(features) > length:
        indices = np.linspace(0, len(features) - 1, length, dtype=np.int64)
        return features[indices]
    return np.pad(features, ((0, length - len(features)), (0, 0)), mode="constant")


class ShanghaiTechFeatures(Dataset):
    def __init__(self, config: DatasetConfig, training: bool) -> None:
        self.config = config
        self.training = training
        list_path = config.train_list if training else config.test_list
        self.entries = [line.strip().split() for line in list_path.read_text(encoding="utf-8").splitlines()]
        self.prompt_features = np.load(config.prompt_features, allow_pickle=False)
        self.video_labels: dict[str, list[str]] = {}
        for line in config.anomaly_labels.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            name, labels = line.split(maxsplit=1)
            self.video_labels[name] = labels.split(",")

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int):
        relative_path, *metadata = self.entries[index]
        feature_path = self.config.feature_root / relative_path
        features = np.asarray(np.load(feature_path, allow_pickle=False), dtype=np.float32)
        video_name = Path(relative_path).stem.removesuffix("_i3d")
        if not self.training:
            return features, video_name

        labels = self.video_labels.get(video_name, [])
        class_indices = [ANOMALY_CLASSES[label] for label in labels] or [0]
        foreground = self.prompt_features[class_indices].reshape(-1, 512).mean(axis=0, keepdims=True)
        background = self.prompt_features[0].reshape(1, 512)
        text_features = np.concatenate((background, foreground), axis=0).astype(np.float32)
        target = float(metadata[0])
        sampled = resample_or_pad(features, self.config.max_sequence_length).astype(np.float32)
        return sampled, text_features, target, class_indices[0]


def bag_classification_loss(
    probabilities: Tensor,
    targets: Tensor,
    sequence_lengths: Tensor,
) -> Tensor:
    scores = probabilities.squeeze(-1)
    pooled: list[Tensor] = []
    for sample, target, length in zip(scores, targets, sequence_lengths, strict=False):
        valid_length = max(1, int(length.item()))
        k = 1 if target.item() == 0 else max(1, valid_length // 16 + 1)
        pooled.append(sample[:valid_length].topk(min(k, valid_length)).values.mean())
    return F.binary_cross_entropy(torch.stack(pooled), targets)


def _relation_targets(labels: Tensor, dtype: torch.dtype) -> Tensor:
    return (labels[:, None] == labels[None, :]).to(dtype=dtype)


def _select_semantic_instances(
    visual_features: Tensor,
    text_features: Tensor,
    probabilities: Tensor,
    labels: Tensor,
    scale: float = 10.0,
) -> tuple[Tensor, Tensor, Tensor]:
    visual = visual_features.transpose(1, 2)
    anomaly_weights = F.normalize((scale * probabilities).exp() - 1, p=1, dim=1)
    normal_weights = F.normalize((scale * (1 - probabilities)).exp() - 1, p=1, dim=1)
    anomaly_vectors = torch.matmul(anomaly_weights.transpose(1, 2), visual).squeeze(1)
    normal_vectors = torch.matmul(normal_weights.transpose(1, 2), visual).squeeze(1)

    video_vectors: list[Tensor] = []
    prompt_vectors: list[Tensor] = []
    relation_labels: list[Tensor] = []
    for index, label in enumerate(labels):
        is_normal = label.item() == 0
        video_vectors.append(anomaly_vectors[index])
        prompt_vectors.append(text_features[index, 0 if is_normal else 1])
        relation_labels.append(label)
        if not is_normal:
            video_vectors.append(normal_vectors[index])
            prompt_vectors.append(text_features[index, 0])
            relation_labels.append(torch.zeros_like(label))
    return torch.stack(video_vectors), torch.stack(prompt_vectors), torch.stack(relation_labels)


def semantic_relation_loss(
    visual_features: Tensor,
    text_features: Tensor,
    probabilities: Tensor,
    labels: Tensor,
    log_scale: Tensor,
) -> Tensor:
    visual, prompts, relations = _select_semantic_instances(
        visual_features,
        text_features,
        probabilities,
        labels,
    )
    visual = F.normalize(visual, dim=-1)
    prompts = F.normalize(prompts, dim=-1)
    logits = log_scale.exp() * visual @ prompts.T
    targets = F.softmax(_relation_targets(relations, logits.dtype) * 10, dim=1)
    return F.kl_div(F.log_softmax(logits, dim=1), targets, reduction="batchmean")


@dataclass(frozen=True, slots=True)
class EvaluationMetrics:
    roc_auc: float
    average_precision_area: float
    false_alarm_rate: float


def evaluate_scores(ground_truth: np.ndarray, segment_scores: np.ndarray) -> EvaluationMetrics:
    frame_scores = np.repeat(segment_scores, 16)[: len(ground_truth)]
    frame_ground_truth = ground_truth[: len(frame_scores)]
    fpr, tpr, _ = roc_curve(frame_ground_truth, frame_scores)
    precision, recall, _ = precision_recall_curve(frame_ground_truth, frame_scores)
    binary = (frame_scores >= 0.5).astype(np.int64)
    tn, fp, _, _ = confusion_matrix(frame_ground_truth, binary, labels=[0, 1]).ravel()
    return EvaluationMetrics(
        roc_auc=float(auc(fpr, tpr)),
        average_precision_area=float(auc(recall, precision)),
        false_alarm_rate=float(fp / max(fp + tn, 1)),
    )


def evaluate_model(model: nn.Module, loader: DataLoader, ground_truth: np.ndarray, device: str) -> EvaluationMetrics:
    scores: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for features, _names in loader:
            features = features.float().to(device, non_blocking=True)
            lengths = (features.abs().amax(dim=2) > 0).sum(dim=1)
            probabilities, _ = model(features, lengths)
            scores.append(probabilities.squeeze(-1).mean(dim=0).cpu().numpy())
    return evaluate_scores(ground_truth, np.concatenate(scores))


def train_model(
    app_config: AppConfig,
    *,
    epochs: int | None = None,
    output_dir: str | Path | None = None,
) -> tuple[Path, EvaluationMetrics]:
    dataset_config = app_config.dataset
    if epochs is not None:
        dataset_config = replace(dataset_config, epochs=epochs)
    device = resolve_device(app_config.runtime.device)
    seed_everything(dataset_config.seed)

    training_data = ShanghaiTechFeatures(dataset_config, training=True)
    test_data = ShanghaiTechFeatures(dataset_config, training=False)
    training_loader = DataLoader(
        training_data,
        batch_size=dataset_config.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.startswith("cuda"),
    )
    test_loader = DataLoader(test_data, batch_size=dataset_config.test_batch_size, shuffle=False)
    ground_truth = np.load(dataset_config.ground_truth, allow_pickle=False)

    model = AnomalyScoringNetwork(app_config.model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=dataset_config.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60, eta_min=0)
    best_state = copy.deepcopy(model.state_dict())
    best_metrics = EvaluationMetrics(0.0, 0.0, 1.0)
    started = time.perf_counter()

    for epoch in range(dataset_config.epochs):
        model.train()
        for features, text_features, targets, class_labels in training_loader:
            lengths = (features.abs().amax(dim=2) > 0).sum(dim=1)
            max_length = int(lengths.max().item())
            features = features[:, :max_length].float().to(device, non_blocking=True)
            text_features = text_features.float().to(device, non_blocking=True)
            targets = targets.float().to(device, non_blocking=True)
            class_labels = class_labels.to(device, non_blocking=True)
            lengths = lengths.to(device)

            probabilities, visual_features = model(features, lengths, text_features)
            classification = bag_classification_loss(probabilities, targets, lengths)
            semantic = semantic_relation_loss(
                visual_features,
                text_features,
                probabilities,
                class_labels,
                model.contrastive_log_scale,
            )
            loss = classification + dataset_config.semantic_loss_weight * semantic
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()

        metrics = evaluate_model(model, test_loader, ground_truth, device)
        print(
            f"epoch={epoch + 1:03d}/{dataset_config.epochs} "
            f"auc={metrics.roc_auc:.4f} ap={metrics.average_precision_area:.4f} "
            f"far={metrics.false_alarm_rate:.4f} elapsed={time.perf_counter() - started:.1f}s"
        )
        if metrics.roc_auc >= best_metrics.roc_auc:
            best_metrics = metrics
            best_state = copy.deepcopy(model.state_dict())

    destination = Path(output_dir or app_config.runtime.checkpoint.parent)
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint = destination / f"vadetector-shanghai-auc-{best_metrics.roc_auc:.4f}.pt"
    torch.save(best_state, checkpoint)
    return checkpoint, best_metrics
