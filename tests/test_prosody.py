import numpy as np
import pytest

from fakes import SR, tone
from voice_mood.prosody import extract_prosody


def test_pitch_of_pure_tone_is_detected() -> None:
    features = extract_prosody(tone(220, 1.5), SR)
    assert features.pitch_median_hz == pytest.approx(220, rel=0.03)
    assert features.voiced_ratio > 0.8


def test_louder_audio_has_higher_loudness() -> None:
    quiet = extract_prosody(tone(220, 1.0, amplitude=0.05), SR)
    loud = extract_prosody(tone(220, 1.0, amplitude=0.5), SR)
    assert loud.loudness_db - quiet.loudness_db == pytest.approx(20, abs=1)


def test_empty_audio_raises_with_shape() -> None:
    with pytest.raises(ValueError, match=r"shape \(0,\)"):
        extract_prosody(np.zeros(0, np.float32), SR)
