from pathlib import Path

import torch

from vadetector.config import ModelConfig
from vadetector.modeling.checkpoints import load_checkpoint
from vadetector.modeling.network import AnomalyScoringNetwork

ROOT = Path(__file__).resolve().parents[1]


EXPECTED = torch.tensor(
    [
        [
            0.004841158166527748,
            4.5725937525276095e-06,
            2.6603954594861534e-09,
            2.6603954594861534e-09,
            2.660426101641633e-09,
            2.6604665137597294e-09,
            2.6604869418633825e-09,
            2.660496933870604e-09,
            2.6605426750592187e-09,
            2.660603515280968e-09,
            2.660674569554544e-09,
            2.660740738846812e-09,
            2.6608013570239564e-09,
            2.660847098212571e-09,
            2.6608573122643975e-09,
            2.6608573122643975e-09,
            2.6608368841607444e-09,
            2.6608624192903108e-09,
            2.6608624192903108e-09,
        ],
        [
            0.0048415688797831535,
            4.573256774165202e-06,
            2.6608368841607444e-09,
            2.660852205238484e-09,
            2.660882625349359e-09,
            2.6609081604789253e-09,
            2.6609334735638868e-09,
            2.660902831408407e-09,
            2.6608368841607444e-09,
            2.6607305247949853e-09,
            2.6606441494436694e-09,
            2.66056798814418e-09,
            2.6604665137597294e-09,
            2.660426101641633e-09,
            2.6604460856560763e-09,
            2.660441200674768e-09,
            2.6604158875898065e-09,
            2.660390574504845e-09,
            2.660354825323452e-09,
        ],
    ],
    dtype=torch.float32,
)


def test_bundled_checkpoint_preserves_legacy_outputs():
    model = AnomalyScoringNetwork(ModelConfig())
    report = load_checkpoint(model, ROOT / "ckpt" / "SH__9774.pkl")
    model.eval()
    features = torch.linspace(-1, 1, steps=2 * 19 * 1024).reshape(2, 19, 1024)
    with torch.inference_mode():
        scores, _ = model(features, torch.tensor([19, 13]))
    assert report.source_format == "legacy-v1"
    assert report.tensors_loaded == 27
    torch.testing.assert_close(scores.squeeze(-1), EXPECTED, rtol=1e-6, atol=1e-8)
