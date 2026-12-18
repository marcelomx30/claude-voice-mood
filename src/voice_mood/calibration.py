"""Calibration: the user dictates phrases while acting out one category at a time;
each phrase is stored as a labelled training sample for the personal model.

Flow (driven by the ler-sentimento skill):
    voice-mood calibrate set calmo   → user dictates ~10 calm sentences
    voice-mood calibrate set animado → ... one category at a time (calmo, animado, puto)
    voice-mood calibrate train       → fits the personal model
"""

import json
import time
from pathlib import Path
from typing import TypedDict

import numpy as np
import numpy.typing as npt

# Short CLI key -> label used everywhere else (mood.py, presentation.py).
# A category the model has <MIN_PER_CATEGORY_TO_TRAIN samples of is simply never predicted,
# so adding one here is safe: it starts "aprendendo" and turns on as feedback arrives.
CATEGORIES: dict[str, str] = {
    "calmo": "calmo",
    "animado": "animado",
    "puto": "puto",
    "triste": "triste",
    "cansado": "cansado",
    "ansioso": "ansioso",
    # Irritated *and* worn out ("de novo isso?"): the usual coding mood; wants a fix, not energy.
    "frustrado": "frustrado",
}
TARGET_PER_CATEGORY = 10
MIN_PER_CATEGORY_TO_TRAIN = 5


class CalibrationSample(TypedDict):
    ts: float
    label: str
    text: str
    embedding: list[float]
    prosody: dict[str, float]
    emotions: dict[str, float]


def resolve_category(key: str) -> str:
    """Example: resolve_category('triste') == 'triste'"""
    if key not in CATEGORIES:
        raise ValueError(f"unknown calibration category {key!r}; expected one of {sorted(CATEGORIES)}")
    return CATEGORIES[key]


class CalibrationStore:
    """Example: store = CalibrationStore(state_path, samples_path); store.set_active('puto')"""

    def __init__(self, state_path: Path, samples_path: Path) -> None:
        self._state_path = state_path
        self._samples_path = samples_path

    def active_label(self) -> str | None:
        if not self._state_path.exists():
            return None
        state: dict[str, str | None] = json.loads(self._state_path.read_text())
        return state.get("label")

    def set_active(self, category_key: str | None) -> None:
        label = resolve_category(category_key) if category_key else None
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        self._state_path.write_text(json.dumps({"label": label, "ts": time.time()}))

    def add_sample(self, label: str, text: str, embedding: npt.NDArray[np.float32],
                   prosody: dict[str, float], emotions: dict[str, float]) -> None:
        sample = CalibrationSample(ts=round(time.time(), 2), label=label, text=text,
                                   embedding=[round(float(v), 5) for v in embedding],
                                   prosody=prosody, emotions=emotions)
        self._samples_path.parent.mkdir(parents=True, exist_ok=True)
        with self._samples_path.open("a") as handle:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")

    def samples(self) -> list[CalibrationSample]:
        if not self._samples_path.exists():
            return []
        return [json.loads(line) for line in self._samples_path.read_text().splitlines() if line.strip()]

    def counts(self) -> dict[str, int]:
        found = {label: 0 for label in CATEGORIES.values()}
        for sample in self.samples():
            found[sample["label"]] = found.get(sample["label"], 0) + 1
        return found

    def reset(self) -> None:
        self._samples_path.unlink(missing_ok=True)
        self.set_active(None)
