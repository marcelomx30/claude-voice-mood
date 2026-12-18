"""A dictation session = one hold-space recording; stored as one JSONL line when it ends.

A status file says whether a session is still being recorded/analysed, so the prompt
hook can wait for the last phrase instead of reading a half-finished session.
"""

import json
import time
from pathlib import Path
from typing import TypedDict

from voice_mood.history import UtteranceRecord

STATUS_IDLE = "idle"
STATUS_BUSY = "busy"


class DictationSession(TypedDict):
    started: float
    ended: float
    phrases: list[UtteranceRecord]


def append_session(path: Path, session: DictationSession) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(session, ensure_ascii=False) + "\n")


def sessions_ended_after(path: Path, cutoff: float) -> list[DictationSession]:
    """Example: sessions_ended_after(p, last_prompt_ts)"""
    if not path.exists():
        return []
    lines = [line for line in path.read_text().splitlines()[-50:] if line.strip()]
    sessions: list[DictationSession] = [json.loads(line) for line in lines]
    return [session for session in sessions if session["ended"] > cutoff]


def write_status(path: Path, status: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"status": status, "ts": time.time()}))


def read_status(path: Path) -> str:
    if not path.exists():
        return STATUS_IDLE
    loaded: dict[str, str] = json.loads(path.read_text())
    return loaded.get("status", STATUS_IDLE)


def read_cursor(path: Path) -> float:
    return float(path.read_text()) if path.exists() else 0.0


def write_cursor(path: Path, value: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(value))
