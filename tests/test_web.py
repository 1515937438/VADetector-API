from pathlib import Path

from fastapi.testclient import TestClient

from vadetector.config import AppConfig, RuntimeConfig
from vadetector.web import create_app


def test_health_and_console_do_not_eagerly_load_models(tmp_path: Path):
    runtime = RuntimeConfig(
        checkpoint=Path(__file__).resolve().parents[1] / "ckpt" / "SH__9774.pkl",
        workspace=tmp_path,
        upload_dir=tmp_path / "uploads",
        output_dir=tmp_path / "outputs",
        feature_cache_dir=tmp_path / "features",
        temp_dir=tmp_path / "tmp",
    )
    client = TestClient(create_app(AppConfig(runtime=runtime)))

    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["checkpoint_available"] is True
    assert response.json()["predictor_loaded"] is False
    assert response.json()["extractor_loaded"] is False

    page = client.get("/")
    assert page.status_code == 200
    assert "Temporal Risk Console" in page.text
