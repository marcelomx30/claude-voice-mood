"""Desktop notifications so the user can see when voice-mood is listening."""

import subprocess
from typing import Protocol

# Same tag => mako/dunst replace the previous bubble instead of stacking them.
SYNC_HINT = "string:x-canonical-private-synchronous:voice-mood"


class MoodNotifier(Protocol):
    def notify(self, title: str, body: str) -> None: ...


class NotifySendNotifier:
    """Example: NotifySendNotifier().notify('🎙 voice-mood', 'gravando')"""

    def __init__(self, timeout_ms: int = 4000) -> None:
        self._timeout_ms = timeout_ms

    def notify(self, title: str, body: str) -> None:
        command = ["notify-send", "-a", "voice-mood", "-h", SYNC_HINT,
                   "-t", str(self._timeout_ms), title, body]
        # Best effort: no notification daemon must never break recording.
        subprocess.run(command, check=False, timeout=3, capture_output=True)
