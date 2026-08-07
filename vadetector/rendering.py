"""Render an accessible anomaly HUD without requiring platform fonts."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from vadetector.errors import InvalidMediaError


def _score_color(score: float, threshold: float) -> tuple[int, int, int]:
    return (72, 104, 255) if score > threshold else (141, 221, 86)


def frame_to_score_index(frame_index: int, total_frames: int, score_count: int) -> int:
    if score_count <= 0:
        raise ValueError("score_count must be positive")
    total = max(total_frames, 1)
    return min(int(frame_index * score_count / total), score_count - 1)


def render_detection_video(
    source: str | Path,
    destination: str | Path,
    scores: np.ndarray,
    *,
    threshold: float,
    frames_per_segment: int,
) -> Path:
    source_path = Path(source).resolve()
    destination_path = Path(destination).resolve()
    destination_path.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        raise InvalidMediaError(f"OpenCV could not decode: {source_path.name}")

    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = max(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
    if width <= 0 or height <= 0:
        capture.release()
        raise InvalidMediaError("Video reports an invalid frame size")

    writer = cv2.VideoWriter(
        str(destination_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise InvalidMediaError(f"Could not create output video: {destination_path}")

    panel_height = max(86, int(height * 0.15))
    margin = max(18, int(width * 0.025))
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            segment = frame_to_score_index(frame_index, total_frames, len(scores))
            score = float(scores[segment])
            color = _score_color(score, threshold)
            label = "ANOMALY" if score > threshold else "NORMAL"

            overlay = frame.copy()
            cv2.rectangle(overlay, (0, height - panel_height), (width, height), (13, 16, 28), -1)
            frame = cv2.addWeighted(overlay, 0.82, frame, 0.18, 0)

            cv2.putText(
                frame,
                "VADETECTOR / TEMPORAL RISK",
                (margin, height - panel_height + 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (218, 224, 240),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"{score:0.3f}",
                (margin, height - 22),
                cv2.FONT_HERSHEY_DUPLEX,
                1.1,
                color,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                label,
                (margin + 118, height - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                color,
                2,
                cv2.LINE_AA,
            )

            bar_left = min(margin + 250, width - margin - 20)
            bar_right = width - margin
            bar_y = height - 34
            if bar_right > bar_left:
                cv2.line(frame, (bar_left, bar_y), (bar_right, bar_y), (63, 70, 92), 8)
                score_x = bar_left + int((bar_right - bar_left) * float(np.clip(score, 0, 1)))
                cv2.line(frame, (bar_left, bar_y), (score_x, bar_y), color, 8)
                threshold_x = bar_left + int((bar_right - bar_left) * threshold)
                cv2.line(frame, (threshold_x, bar_y - 9), (threshold_x, bar_y + 9), (245, 245, 245), 1)

            progress_x = int(width * min(frame_index / total_frames, 1.0))
            cv2.line(frame, (0, height - 2), (progress_x, height - 2), color, 3)
            writer.write(frame)
            frame_index += 1
    finally:
        capture.release()
        writer.release()

    return destination_path
