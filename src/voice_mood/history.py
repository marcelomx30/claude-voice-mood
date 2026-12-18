"""Append-only JSONL log of analysed utterances. No audio is ever written to disk."""

import json
import time
from pathlib import Path
from typing import TypedDict


class UtteranceRecord(TypedDict):
    ts: float
    text: str
    emotions: dict[str, float]
    prosody: dict[str, float]
    zscores: dict[str, float]
    arousal_z: float
    label: str
    # "pessoal" (trained on the user's calibration) or "regras" (fixed rules in mood.py).
    model: str
    confidence: float
    calibrating: bool
    # Category the user was acting out, when this phrase was a calibration sample.
    calibration_label: str | None


def append_record(path: Path, record: UtteranceRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_recent(path: Path, window_s: float, now: float | None = None) -> list[UtteranceRecord]:
    """Records from the last window_s seconds. Example: read_recent(p, 180)"""
    if not path.exists():
        return []
    cutoff = (now if now is not None else time.time()) - window_s
    recent: list[UtteranceRecord] = []
    for line in _tail_lines(path, 500):
        record: UtteranceRecord = json.loads(line)
        if record["ts"] >= cutoff:
            recent.append(record)
    return recent


def _tail_lines(path: Path, count: int) -> list[str]:
    # History grows forever; only the tail can be inside any sane window.
    lines = path.read_text().splitlines()
    return [line for line in lines[-count:] if line.strip()]
