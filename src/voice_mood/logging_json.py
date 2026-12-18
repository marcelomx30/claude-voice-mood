"""Structured JSON log lines on stderr (journald captures them for the systemd service)."""

import json
import sys


def log_event(event: str, **fields: object) -> None:
    """Example: log_event('phrase', label='puto', angry=0.9)"""
    print(json.dumps({"event": event, **fields}, ensure_ascii=False), file=sys.stderr, flush=True)
