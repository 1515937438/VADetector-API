import pytest
import torch

from vadetector.postprocess import smooth_scores, summarize_scores


def test_sliding_smoothing_retains_legacy_right_zero_padding():
    scores = torch.tensor([0.3, 0.6, 0.9, 0.0])
    actual = smooth_scores(scores, "sliding", 3)
    expected = torch.tensor([0.6, 0.5, 0.3, 0.0])
    torch.testing.assert_close(actual, expected)


def test_fixed_smoothing_pads_to_complete_window():
    scores = torch.tensor([0.2, 0.4, 0.9])
    actual = smooth_scores(scores, "fixed", 2)
    expected = torch.tensor([0.3, 0.3, 0.45, 0.45])
    torch.testing.assert_close(actual, expected)


def test_summary_uses_strict_threshold():
    summary = summarize_scores(torch.tensor([0.2, 0.5, 0.8]).numpy(), 0.5)
    assert summary.peak_segment == 2
    assert summary.maximum == pytest.approx(0.8)
    assert summary.abnormal_ratio == pytest.approx(1 / 3)
    assert summary.is_abnormal is True
