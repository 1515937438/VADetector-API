import pytest

from vadetector.rendering import frame_to_score_index


def test_frame_to_score_index_spreads_scores_over_full_video_duration():
    total_frames = 100
    score_count = 4

    assert frame_to_score_index(0, total_frames, score_count) == 0
    assert frame_to_score_index(24, total_frames, score_count) == 0
    assert frame_to_score_index(25, total_frames, score_count) == 1
    assert frame_to_score_index(50, total_frames, score_count) == 2
    assert frame_to_score_index(75, total_frames, score_count) == 3
    assert frame_to_score_index(99, total_frames, score_count) == 3


def test_frame_to_score_index_rejects_empty_score_series():
    with pytest.raises(ValueError, match="score_count"):
        frame_to_score_index(0, 100, 0)