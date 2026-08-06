"""Command-line interface for serving, diagnosis, video, and feature inference."""

from __future__ import annotations

import argparse
import json
import threading
import uuid
import webbrowser
from dataclasses import asdict
from pathlib import Path

import numpy as np

from vadetector import __version__
from vadetector.config import PROJECT_ROOT, AppConfig
from vadetector.service import DetectorService


def _doctor(config: AppConfig) -> int:
    checks = {
        "version": __version__,
        "project_root": str(PROJECT_ROOT),
        "checkpoint": {
            "path": str(config.runtime.checkpoint),
            "available": config.runtime.checkpoint.is_file(),
        },
        "i3d_rgb_weights": {
            "path": str(PROJECT_ROOT / "video_features/models/i3d/checkpoints/i3d_rgb.pt"),
            "available": (PROJECT_ROOT / "video_features/models/i3d/checkpoints/i3d_rgb.pt").is_file(),
        },
    }
    try:
        import torch

        checks["torch"] = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except ImportError as exc:
        checks["torch"] = {"available": False, "error": str(exc)}
    print(json.dumps(checks, indent=2, ensure_ascii=False))
    return 0 if checks["checkpoint"]["available"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vadetector", description="VADetector Platform CLI")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="Start the API and browser console")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--open-browser", action="store_true")

    detect = subparsers.add_parser("detect", help="Detect anomalies in one video")
    detect.add_argument("video", type=Path)
    detect.add_argument("--threshold", type=float, default=0.5)
    detect.add_argument("--no-render", action="store_true")

    features = subparsers.add_parser("features", help="Score a precomputed I3D .npy file")
    features.add_argument("path", type=Path)
    features.add_argument("--threshold", type=float, default=0.5)

    train = subparsers.add_parser("train", help="Train on configured ShanghaiTech features")
    train.add_argument("--epochs", type=int)
    train.add_argument("--output-dir", type=Path)

    subparsers.add_parser("doctor", help="Inspect models, dependencies, and CUDA")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = AppConfig()
    if args.command == "doctor":
        return _doctor(config)
    if args.command == "serve":
        if args.open_browser:
            threading.Timer(1.2, lambda: webbrowser.open(f"http://{args.host}:{args.port}")).start()
        import uvicorn

        uvicorn.run("app:app", host=args.host, port=args.port, reload=False, workers=1)
        return 0
    if args.command == "features":
        features = np.load(args.path, allow_pickle=False)
        prediction = DetectorService(config).detect_features(features, args.threshold)
        print(json.dumps({"scores": prediction.scores.tolist(), "summary": asdict(prediction.summary)}, indent=2))
        return 0
    if args.command == "detect":
        service = DetectorService(config)
        result = service.detect_video(
            args.video,
            uuid.uuid4().hex,
            render_video=not args.no_render,
            threshold=args.threshold,
            progress=lambda stage, percent: print(f"[{percent:3d}%] {stage}"),
        )
        print(json.dumps(result.to_api_dict(str(result.video_path) if result.video_path else None), indent=2))
        return 0
    if args.command == "train":
        from vadetector.training import train_model

        checkpoint, metrics = train_model(config, epochs=args.epochs, output_dir=args.output_dir)
        print(json.dumps({"checkpoint": str(checkpoint), "metrics": asdict(metrics)}, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
