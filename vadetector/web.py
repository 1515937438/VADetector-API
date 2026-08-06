"""FastAPI application factory and HTTP routes."""

from __future__ import annotations

import asyncio
import re
import uuid
from dataclasses import asdict
from pathlib import Path

import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from vadetector import __version__
from vadetector.config import AppConfig
from vadetector.errors import VADetectorError
from vadetector.jobs import JobStatus, jobs
from vadetector.service import DetectorService

STATIC_DIR = Path(__file__).resolve().parent / "static"
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def _clean_filename(filename: str | None) -> str:
    cleaned = _SAFE_NAME.sub("_", Path(filename or "video.mp4").name).strip("._")
    return cleaned or "video.mp4"


async def _save_upload(upload: UploadFile, destination: Path, max_bytes: int) -> int:
    size = 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with destination.open("wb") as output:
            while chunk := await upload.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(status_code=413, detail="Upload exceeds configured size limit")
                output.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()
    return size


def create_app(config: AppConfig | None = None, service: DetectorService | None = None) -> FastAPI:
    detector = service or DetectorService(config)
    app = FastAPI(
        title="VADetector Platform",
        version=__version__,
        description="I3D-powered temporal video anomaly scoring and visualization.",
    )
    app.state.detector = detector
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def console() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, object]:
        return {"version": __version__, **detector.health()}

    @app.get("/api/config")
    async def public_config() -> dict[str, object]:
        return detector.public_config()

    def run_job(job_id: str, source: Path, render_video: bool, threshold: float) -> None:
        jobs.begin(job_id)
        try:
            result = detector.detect_video(
                source,
                job_id,
                render_video=render_video,
                threshold=threshold,
                progress=lambda stage, percent: jobs.update_progress(job_id, stage, percent),
            )
            payload = result.to_api_dict(
                f"/api/video/{job_id}" if result.video_path is not None else None
            )
            jobs.complete(job_id, payload)
        except Exception as exc:  # The API exposes a concise error; server logs retain the exception type.
            jobs.fail(job_id, f"{type(exc).__name__}: {exc}")
        finally:
            if not detector.config.runtime.keep_uploads:
                source.unlink(missing_ok=True)

    async def accept_video(upload: UploadFile) -> tuple[str, Path, str]:
        filename = _clean_filename(upload.filename)
        suffix = Path(filename).suffix.lower()
        if suffix not in detector.config.runtime.allowed_video_extensions:
            allowed = ", ".join(detector.config.runtime.allowed_video_extensions)
            raise HTTPException(status_code=415, detail=f"Unsupported video type. Allowed: {allowed}")
        job_id = uuid.uuid4().hex
        destination = detector.config.runtime.upload_dir / f"{job_id}{suffix}"
        await _save_upload(
            upload,
            destination,
            detector.config.runtime.max_upload_mb * 1024 * 1024,
        )
        jobs.create(job_id, filename)
        return job_id, destination, filename

    @app.post("/api/jobs", status_code=202)
    async def create_job(
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...),
        render_video: bool = Query(True),
        threshold: float = Query(0.5, ge=0.0, le=1.0),
    ) -> dict[str, object]:
        job_id, source, filename = await accept_video(file)
        background_tasks.add_task(run_job, job_id, source, render_video, threshold)
        return {
            "job_id": job_id,
            "filename": filename,
            "status": JobStatus.QUEUED.value,
            "status_url": f"/api/jobs/{job_id}",
        }

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str) -> dict[str, object]:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job.to_dict()

    @app.post("/api/detect")
    async def detect_compatibility_endpoint(
        file: UploadFile = File(...),
        save_video: bool = Query(True),
        threshold: float = Query(0.5, ge=0.0, le=1.0),
    ) -> JSONResponse:
        job_id, source, _ = await accept_video(file)
        jobs.begin(job_id)
        try:
            result = await asyncio.to_thread(
                detector.detect_video,
                source,
                job_id,
                render_video=save_video,
                threshold=threshold,
                progress=lambda stage, percent: jobs.update_progress(job_id, stage, percent),
            )
            video_url = f"/api/video/{job_id}" if result.video_path is not None else None
            result_payload = result.to_api_dict(video_url)
            jobs.complete(job_id, result_payload)
            summary = result.prediction.summary
            return JSONResponse(
                {
                    "video_id": job_id,
                    "num_segments": int(result.scores.size),
                    "scores": result.scores.tolist(),
                    "max_score": summary.maximum,
                    "mean_score": summary.mean,
                    "is_abnormal": summary.is_abnormal,
                    "time_cost": asdict(result.timings),
                    "result_video": video_url,
                    "summary": asdict(summary),
                }
            )
        except VADetectorError as exc:
            jobs.fail(job_id, str(exc))
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            if not detector.config.runtime.keep_uploads:
                source.unlink(missing_ok=True)

    @app.post("/api/features")
    async def detect_features(
        file: UploadFile = File(...),
        threshold: float = Query(0.5, ge=0.0, le=1.0),
    ) -> dict[str, object]:
        if Path(file.filename or "").suffix.lower() != ".npy":
            raise HTTPException(status_code=415, detail="Feature upload must be a .npy file")
        raw = await file.read()
        await file.close()
        if len(raw) > detector.config.runtime.max_upload_mb * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Feature file is too large")
        import io

        try:
            features = np.load(io.BytesIO(raw), allow_pickle=False)
            prediction = await asyncio.to_thread(detector.detect_features, features, threshold)
        except (ValueError, VADetectorError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "num_segments": int(prediction.scores.size),
            "scores": prediction.scores.tolist(),
            "summary": asdict(prediction.summary),
        }

    @app.get("/api/video/{job_id}")
    async def result_video(job_id: str) -> FileResponse:
        job = jobs.get(job_id)
        path = detector.config.runtime.output_dir / f"{job_id}.mp4"
        if job is None or job.status is not JobStatus.COMPLETED or not path.is_file():
            raise HTTPException(status_code=404, detail="Result video not found")
        return FileResponse(path, media_type="video/mp4", filename=f"vadetector-{job_id}.mp4")

    @app.exception_handler(VADetectorError)
    async def detector_error_handler(_request, exc: VADetectorError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    return app
