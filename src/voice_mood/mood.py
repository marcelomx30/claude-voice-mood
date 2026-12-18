"""Turns emotion scores + prosody z-scores into one human label (in PT-BR, for the skill).

Rules, not a trained model: emotion2vec is weak on spontaneous Brazilian Portuguese
(PT-BR SER papers report F1 ~0.57–0.73), so a raised voice relative to the user's own
baseline is weighted as heavily as the classifier's 'angry' score.
"""

from dataclasses import dataclass

AROUSAL_FEATURES = ("loudness_db", "pitch_median_hz", "pitch_std_hz")


@dataclass(frozen=True)
class MoodReading:
    label: str
    arousal_z: float
    angry: float
    sad: float
    happy: float
    calibrating: bool


def arousal_from_z(zscores: dict[str, float]) -> float:
    """Mean of loudness/pitch z-scores. Example: arousal_from_z({'loudness_db': 2, ...})"""
    return round(sum(zscores[name] for name in AROUSAL_FEATURES) / len(AROUSAL_FEATURES), 2)


def classify_mood(emotions: dict[str, float], arousal_z: float, calibrating: bool) -> MoodReading:
    angry, sad, happy = (emotions.get(k, 0.0) for k in ("angry", "sad", "happy"))
    arousal = 0.0 if calibrating else arousal_z
    label = _pick_label(angry, sad, happy, arousal)
    return MoodReading(label, arousal_z, angry, sad, happy, calibrating)


def _pick_label(angry: float, sad: float, happy: float, arousal: float) -> str:
    if angry >= 0.5 or (arousal >= 1.5 and angry >= 0.2):
        return "puto"
    if arousal >= 1.0:
        return "agitado"
    if happy >= 0.5:
        return "animado"
    if sad >= 0.5 or arousal <= -1.0:
        return "triste" if sad >= 0.5 else "cansado"
    return "calmo"
