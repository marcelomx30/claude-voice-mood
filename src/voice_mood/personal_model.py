"""A small classifier trained on the user's own calibration phrases.

Generic emotion2vec mislabels this user's lively PT-BR speech as angry (raiva 1.0 on a
calm question, 0.0 on an acted "puto!" — 2026-12-18), so we fit a linear probe on its
embedding + the user's prosody. A linear probe on frozen emotion2vec features is the
setup the emotion2vec paper itself evaluates, and works with few samples per class.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from voice_mood.calibration import MIN_PER_CATEGORY_TO_TRAIN, CalibrationSample

PROSODY_KEYS = ("loudness_db", "pitch_median_hz", "pitch_std_hz", "voiced_ratio", "onset_rate")
# Legacy label from the first, *acted* calibration (2026-12-18): acted tiredness sounded
# exactly like calm (CV 69% → 89% when merged), so those samples count as calm. Real
# 'cansado'/'triste' samples now come from in-use feedback under their own labels.
MERGED_LABELS = {"cansado/pra baixo": "calmo"}
# Prosody is 5 numbers vs 768 embedding dims; repeat it so it isn't drowned by regularisation.
PROSODY_WEIGHT = 8


def feature_vector(embedding: npt.NDArray[np.float32], prosody: dict[str, float]) -> npt.NDArray[np.float64]:
    """Example: feature_vector(np.zeros(768, np.float32), prosody_dict).shape == (808,)"""
    prosodic = np.array([prosody[key] for key in PROSODY_KEYS], dtype=np.float64)
    return np.concatenate([embedding.astype(np.float64), np.tile(prosodic, PROSODY_WEIGHT)])


@dataclass(frozen=True)
class PersonalPrediction:
    label: str
    confidence: float


@dataclass(frozen=True)
class TrainReport:
    samples: int
    labels: list[str]
    cv_accuracy: float
    confusion: dict[str, dict[str, int]]


def trainable_counts(samples: list[CalibrationSample]) -> dict[str, int]:
    """Samples per label after legacy merges. Example: trainable_counts(store.samples())['puto']"""
    counts: dict[str, int] = {}
    for sample in _merge_labels(samples):
        counts[sample["label"]] = counts.get(sample["label"], 0) + 1
    return counts


def _merge_labels(samples: list[CalibrationSample]) -> list[CalibrationSample]:
    return [s | {"label": MERGED_LABELS.get(s["label"], s["label"])} for s in samples]  # type: ignore[misc]


def _check_trainable(samples: list[CalibrationSample]) -> list[str]:
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample["label"]] = counts.get(sample["label"], 0) + 1
    usable = sorted(label for label, n in counts.items() if n >= MIN_PER_CATEGORY_TO_TRAIN)
    if len(usable) < 2:
        raise ValueError(f"need ≥{MIN_PER_CATEGORY_TO_TRAIN} samples in ≥2 categories, got {counts}")
    return usable


def _build_pipeline():  # type: ignore[no-untyped-def]  # sklearn has no stubs
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # alpha=1/C (sklearn ≥1.10). Strong regularisation: ~40 samples vs 808 features.
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=10.0, max_iter=2000))


def _cross_validate(x: npt.NDArray[np.float64], y: npt.NDArray[np.str_], labels: list[str]) -> TrainReport:
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    folds = min(5, min(int(np.sum(y == label)) for label in labels))
    predicted = cross_val_predict(_build_pipeline(), x, y, cv=StratifiedKFold(folds, shuffle=True, random_state=0))
    confusion = {t: {p: int(np.sum((y == t) & (predicted == p))) for p in labels} for t in labels}
    return TrainReport(len(y), labels, round(float(np.mean(predicted == y)), 3), confusion)


def train_personal_model(samples: list[CalibrationSample], path: Path) -> TrainReport:
    """Fits, cross-validates and saves. Example: train_personal_model(store.samples(), cfg.personal_model_path)"""
    import joblib

    samples = _merge_labels(samples)
    labels = _check_trainable(samples)
    kept = [s for s in samples if s["label"] in labels]
    x = np.stack([feature_vector(np.asarray(s["embedding"], np.float32), s["prosody"]) for s in kept])
    y = np.array([s["label"] for s in kept])
    report = _cross_validate(x, y, labels)
    model = _build_pipeline().fit(x, y)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return report


class PersonalModel:
    """Reloads itself when the file changes, so `calibrate train` takes effect without a restart."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._loaded_mtime: float | None = None
        self._model = None

    def predict(self, embedding: npt.NDArray[np.float32], prosody: dict[str, float]) -> PersonalPrediction | None:
        if not self._refresh():
            return None
        probabilities = self._model.predict_proba(feature_vector(embedding, prosody)[None, :])[0]  # type: ignore[union-attr]
        best = int(np.argmax(probabilities))
        return PersonalPrediction(str(self._model.classes_[best]), round(float(probabilities[best]), 3))  # type: ignore[union-attr]

    def _refresh(self) -> bool:
        if not self._path.exists():
            self._model, self._loaded_mtime = None, None
            return False
        mtime = self._path.stat().st_mtime
        if mtime != self._loaded_mtime:
            import joblib

            self._model, self._loaded_mtime = joblib.load(self._path), mtime
        return True
