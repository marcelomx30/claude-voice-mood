from pathlib import Path

import pytest

from voice_mood.baseline import VoiceBaseline, load_baseline, save_baseline
from voice_mood.emotion import normalize_label
from voice_mood.mood import arousal_from_z, classify_mood


def _features(loud: float, pitch: float) -> dict[str, float]:
    return {"loudness_db": loud, "pitch_median_hz": pitch, "pitch_std_hz": 20.0, "onset_rate": 4.0}


def test_normalize_label_keeps_english_half() -> None:
    assert normalize_label("生气/angry") == "angry"


def test_high_angry_score_is_puto_even_when_calibrating() -> None:
    assert classify_mood({"angry": 0.7}, 0.0, calibrating=True).label == "puto"


def test_shouting_with_some_anger_is_puto() -> None:
    assert classify_mood({"angry": 0.25, "neutral": 0.6}, 1.8, calibrating=False).label == "puto"


def test_raised_voice_is_ignored_while_calibrating() -> None:
    assert classify_mood({"neutral": 0.9}, 2.0, calibrating=True).label == "calmo"


def test_low_arousal_is_tired() -> None:
    assert classify_mood({"neutral": 0.9}, -1.3, calibrating=False).label == "cansado"


def test_sad_score_is_triste() -> None:
    assert classify_mood({"sad": 0.7}, 0.0, calibrating=False).label == "triste"


def test_baseline_zscore_flags_a_shout() -> None:
    baseline = VoiceBaseline()
    for i in range(30):
        baseline.update(_features(-25 + (i % 3), 130 + (i % 5)), max_n=200)
    z = baseline.zscores(_features(-10, 180))
    assert arousal_from_z(z) > 2


def test_baseline_round_trips_through_disk(tmp_path: Path) -> None:
    baseline = VoiceBaseline()
    for i in range(5):
        baseline.update(_features(-20 - i, 120 + i), max_n=200)
    save_baseline(tmp_path / "b.json", baseline)
    loaded = load_baseline(tmp_path / "b.json")
    assert loaded.samples == 5
    assert loaded.stats["loudness_db"].mean == pytest.approx(baseline.stats["loudness_db"].mean)


def test_zscore_is_zero_with_too_few_samples_and_clipped_after() -> None:
    baseline = VoiceBaseline()
    for i in range(3):
        baseline.update(_features(-25 + i * 0.1, 130), max_n=200)
    assert baseline.zscores(_features(0, 130))["loudness_db"] == 0.0
    for i in range(10):
        baseline.update(_features(-25 + (i % 2) * 0.1, 130), max_n=200)
    assert baseline.zscores(_features(0, 130))["loudness_db"] == 5.0
