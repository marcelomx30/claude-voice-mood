"""Collapses the utterances of the last few minutes into what the skill reads."""

from collections import Counter
from typing import TypedDict

from voice_mood.history import UtteranceRecord

# Worst-first: if any utterance in the window was 'puto', that is the headline.
LABEL_SEVERITY = ("puto", "frustrado", "ansioso", "agitado", "triste", "cansado", "animado", "calmo")
# A clip the model is this sure is angry is the headline even if it's 1 of 5:
# a single shout got buried under 4 calm clips on 2026-12-18.
CERTAIN_ANGER = 0.8


class MoodSummary(TypedDict):
    utterances: int
    label: str
    label_counts: dict[str, int]
    peak_angry: float
    mean_arousal_z: float
    peak_arousal_z: float
    seconds_since_last: float
    calibrating: bool


def summarize(records: list[UtteranceRecord], now: float) -> MoodSummary | None:
    """None when nothing was heard. Example: summarize(read_recent(p, 180), time.time())"""
    if not records:
        return None
    counts = Counter(r["label"] for r in records)
    arousals = [r["arousal_z"] for r in records]
    return MoodSummary(
        utterances=len(records),
        label="puto" if any(_rules_certain_anger(r) for r in records) else _headline(counts),
        label_counts=dict(counts),
        peak_angry=max(r["emotions"].get("angry", 0.0) for r in records),
        mean_arousal_z=round(sum(arousals) / len(arousals), 2),
        peak_arousal_z=max(arousals),
        seconds_since_last=round(now - records[-1]["ts"], 1),
        calibrating=records[-1]["calibrating"],
    )


def _rules_certain_anger(record: UtteranceRecord) -> bool:
    # The personal model already knows this user's anger; only the generic rules need the override.
    return record.get("model", "regras") == "regras" and record["emotions"].get("angry", 0.0) >= CERTAIN_ANGER


def _headline(counts: Counter[str]) -> str:
    for label in LABEL_SEVERITY:
        # One stray loud word shouldn't mark a whole message as 'puto'.
        if counts[label] and (label == "calmo" or counts[label] / sum(counts.values()) >= 0.3):
            return label
    return counts.most_common(1)[0][0]
