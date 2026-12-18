"""Learning from the user's corrections instead of an up-front calibration session.

Up-front acted calibration was too slow and acted tones in blocks taught the model
recording-session drift (2026-12-18). Now: every phrase's embedding is cached; when
Claude asks "was phrase 3 angry?" and the user answers, those phrases become
training samples and the personal model is refit on the spot.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np
import numpy.typing as npt

from voice_mood.calibration import CalibrationStore, resolve_category
from voice_mood.history import UtteranceRecord

# Keep embeddings of this many recent phrases (~6 KB each); feedback only targets the last prompt.
CACHE_KEEP = 300


class CachedPhrase(TypedDict):
    ts: float
    text: str
    embedding: list[float]
    prosody: dict[str, float]
    emotions: dict[str, float]


class EmbeddingCache:
    """Example: EmbeddingCache(path).add(record, embedding); EmbeddingCache(path).find([ts])"""

    def __init__(self, path: Path) -> None:
        self._path = path

    def add(self, record: UtteranceRecord, embedding: npt.NDArray[np.float32]) -> None:
        entry = CachedPhrase(ts=record["ts"], text=record["text"], prosody=record["prosody"],
                             emotions=record["emotions"], embedding=[round(float(v), 5) for v in embedding])
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self._trim()

    def find(self, timestamps: list[float]) -> list[CachedPhrase]:
        wanted = set(timestamps)
        return [entry for entry in self._entries() if entry["ts"] in wanted]

    def _entries(self) -> list[CachedPhrase]:
        if not self._path.exists():
            return []
        return [json.loads(line) for line in self._path.read_text().splitlines() if line.strip()]

    def _trim(self) -> None:
        lines = self._path.read_text().splitlines()
        if len(lines) > CACHE_KEEP + 100:  # trim in batches, not on every write
            self._path.write_text("\n".join(lines[-CACHE_KEEP:]) + "\n")


class DeliveredPhrase(TypedDict):
    ts: float
    label: str


def previous_prompt_path(last_path: Path) -> Path:
    return last_path.with_name("previous_prompt.json")


def save_last_prompt(path: Path, phrases: list[UtteranceRecord]) -> None:
    """The hook records what it showed, so 'frase 3' in feedback means the same phrase.

    The one before is kept too: when the user *dictates* the answer to "was phrase 3
    angry?", that answer becomes the last prompt and the question was about the previous.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.replace(previous_prompt_path(path))
    delivered = [DeliveredPhrase(ts=p["ts"], label=p["label"]) for p in phrases]
    path.write_text(json.dumps(delivered, ensure_ascii=False))


def load_last_prompt(path: Path) -> list[DeliveredPhrase]:
    if not path.exists():
        raise FileNotFoundError(f"no dictated prompt recorded yet at {path}; dictate one first")
    loaded: list[DeliveredPhrase] = json.loads(path.read_text())
    return loaded


def pick_phrases(delivered: list[DeliveredPhrase], numbers: list[int] | None) -> list[DeliveredPhrase]:
    """1-based, as shown to the user. Example: pick_phrases(d, [3]) -> [d[2]]"""
    if numbers is None:
        return delivered
    bad = [n for n in numbers if not 1 <= n <= len(delivered)]
    if bad:
        raise ValueError(f"phrase numbers {bad} out of range; last prompt had 1..{len(delivered)}")
    return [delivered[n - 1] for n in numbers]


@dataclass(frozen=True)
class FeedbackResult:
    added: int
    labels: list[str]


def apply_feedback(cache: EmbeddingCache, store: CalibrationStore, chosen: list[DeliveredPhrase],
                   correct_key: str | None) -> FeedbackResult:
    """correct_key=None means 'you got it right': each phrase keeps its predicted label."""
    by_ts = {p["ts"]: p for p in chosen}
    labels: list[str] = []
    for entry in cache.find(list(by_ts)):
        label = resolve_category(correct_key) if correct_key else by_ts[entry["ts"]]["label"]
        store.add_sample(label, entry["text"], np.asarray(entry["embedding"], np.float32),
                         entry["prosody"], entry["emotions"])
        labels.append(label)
    return FeedbackResult(added=len(labels), labels=labels)
