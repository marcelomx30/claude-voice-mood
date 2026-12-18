"""Detects when Claude Code's /voice is recording, by looking at PipeWire capture streams.

Claude Code captures through ALSA (cpal, or arecord/SoX as fallback); pipewire-alsa
exposes that as a Stream/Input/Audio node named 'alsa_capture.<process>'. So "a capture
stream owned by claude exists" == "the user is holding space to dictate".
"""

import json
import subprocess
from typing import Protocol

PwObjects = list[dict[str, object]]
CLAUDE_MARKERS = ("claude",)
# The recorders Claude Code may spawn instead of its native module.
# arecord is a symlink to aplay, so its stream is named alsa_capture.aplay (seen 2026-12-18).
FALLBACK_RECORDERS = ("arecord", "aplay", "sox", "rec")


class PipeWireGraphReader(Protocol):
    def read_objects(self) -> PwObjects: ...


class PwDumpReader:
    """Example: PwDumpReader().read_objects()  # same JSON as `pw-dump`"""

    def read_objects(self) -> PwObjects:
        completed = subprocess.run(["pw-dump"], capture_output=True, text=True, timeout=3, check=True)
        parsed: PwObjects = json.loads(completed.stdout)
        return parsed


def _props(obj: dict[str, object]) -> dict[str, object]:
    info = obj.get("info")
    if not isinstance(info, dict):
        return {}
    props = info.get("props")
    return props if isinstance(props, dict) else {}


def _stream_owner(props: dict[str, object]) -> str:
    # 'alsa_capture.claude' -> 'claude'; native PipeWire clients set application.name.
    node_name = str(props.get("node.name", ""))
    owner = node_name.removeprefix("alsa_capture.")
    return f"{owner} {props.get('application.name', '')}".lower()


def is_claude_owner(owner: str) -> bool:
    """Example: is_claude_owner('claude pipewire alsa [claude]') is True"""
    return any(marker in owner for marker in CLAUDE_MARKERS)


class ClaudeMicWatcher:
    """Example: if ClaudeMicWatcher(PwDumpReader()).is_dictating(): start_recording()"""

    def __init__(self, reader: PipeWireGraphReader, own_process: str) -> None:
        self._reader = reader
        self._own_process = own_process.lower()

    def is_dictating(self) -> bool:
        for obj in self._reader.read_objects():
            props = _props(obj)
            if props.get("media.class") != "Stream/Input/Audio":
                continue
            owner = _stream_owner(props)
            if self._own_process in owner:
                continue
            if is_claude_owner(owner) or self._is_fallback_recorder(owner):
                return True
        return False

    def _is_fallback_recorder(self, owner: str) -> bool:
        # arecord/sox started by anything else would also match; acceptable, they're rare here.
        return any(owner.startswith(name) for name in FALLBACK_RECORDERS)
