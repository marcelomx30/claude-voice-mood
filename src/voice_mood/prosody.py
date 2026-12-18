"""Prosodic features: how loud, how high, how varied and how fast the voice is.

These are the classic arousal cues from the SER literature — anger and excitement
raise loudness, pitch and pitch variability; tiredness/sadness lower them.
"""

from dataclasses import asdict, dataclass

import librosa
import numpy as np
import numpy.typing as npt

PITCH_MIN_HZ = 65.0
PITCH_MAX_HZ = 500.0


@dataclass(frozen=True)
class ProsodyFeatures:
    duration_s: float
    loudness_db: float
    pitch_median_hz: float
    pitch_std_hz: float
    voiced_ratio: float
    # Onsets per second ≈ syllable rate; a rough speaking-speed proxy.
    onset_rate: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def extract_prosody(audio: npt.NDArray[np.float32], sample_rate: int) -> ProsodyFeatures:
    """Example: extract_prosody(np.zeros(16000, np.float32) + tone, 16000).pitch_median_hz"""
    if audio.size == 0:
        raise ValueError(f"extract_prosody needs non-empty mono audio, got shape {audio.shape}")
    duration = audio.size / sample_rate
    pitch_median, pitch_std, voiced_ratio = _pitch_stats(audio, sample_rate)
    return ProsodyFeatures(
        duration_s=round(duration, 2),
        loudness_db=round(_loudness_db(audio), 2),
        pitch_median_hz=round(pitch_median, 1),
        pitch_std_hz=round(pitch_std, 1),
        voiced_ratio=round(voiced_ratio, 3),
        onset_rate=round(_onset_rate(audio, sample_rate, duration), 2),
    )


def _loudness_db(audio: npt.NDArray[np.float32]) -> float:
    # 90th percentile of frame RMS: tracks how loud the loud parts are, ignoring pauses.
    rms = librosa.feature.rms(y=audio)[0]
    return float(20.0 * np.log10(np.percentile(rms, 90) + 1e-9))


def _pitch_stats(audio: npt.NDArray[np.float32], sample_rate: int) -> tuple[float, float, float]:
    f0, voiced_flag, _ = librosa.pyin(
        audio, fmin=PITCH_MIN_HZ, fmax=PITCH_MAX_HZ, sr=sample_rate, frame_length=1024
    )
    voiced = f0[voiced_flag & ~np.isnan(f0)]
    voiced_ratio = float(np.mean(voiced_flag)) if voiced_flag.size else 0.0
    if voiced.size == 0:
        return 0.0, 0.0, voiced_ratio
    return float(np.median(voiced)), float(np.std(voiced)), voiced_ratio


def _onset_rate(audio: npt.NDArray[np.float32], sample_rate: int, duration: float) -> float:
    onsets = librosa.onset.onset_detect(y=audio, sr=sample_rate, units="time")
    return float(len(onsets) / duration) if duration > 0 else 0.0
