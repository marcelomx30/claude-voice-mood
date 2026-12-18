"""Claude Code UserPromptSubmit hook: attaches the voice reading of the dictation to the prompt.

Prints nothing when the prompt was typed (no new dictation since the last prompt).
"""

import json
import time
from typing import TypedDict

from voice_mood.calibration import CATEGORIES, MIN_PER_CATEGORY_TO_TRAIN, CalibrationStore
from voice_mood.config import VoiceMoodConfig
from voice_mood.feedback import save_last_prompt
from voice_mood.history import UtteranceRecord
from voice_mood.presentation import claude_context, terminal_view
from voice_mood.sessions import STATUS_BUSY, read_cursor, read_status, sessions_ended_after, write_cursor
from voice_mood.summary import summarize

# A dictation older than this was abandoned, not meant for the prompt being sent now.
MAX_SESSION_AGE_S = 600.0


class HookSpecificOutput(TypedDict):
    hookEventName: str
    additionalContext: str


class HookOutput(TypedDict):
    hookSpecificOutput: HookSpecificOutput
    systemMessage: str


def wait_until_idle(config: VoiceMoodConfig) -> None:
    # The user may hit Enter while the last phrase is still being analysed.
    deadline = time.monotonic() + config.hook_wait_s
    while read_status(config.status_path) == STATUS_BUSY and time.monotonic() < deadline:
        time.sleep(0.2)


def collect_new_phrases(config: VoiceMoodConfig, now: float) -> list[UtteranceRecord]:
    cutoff = max(read_cursor(config.cursor_path), now - MAX_SESSION_AGE_S)
    write_cursor(config.cursor_path, now)
    sessions = sessions_ended_after(config.sessions_path, cutoff)
    return [phrase for session in sessions for phrase in session["phrases"]]


def model_status(config: VoiceMoodConfig) -> str:
    """One line telling Claude which model labelled the phrases and where calibration stands."""
    from voice_mood.personal_model import trainable_counts

    store = CalibrationStore(config.calibration_state_path, config.calibration_samples_path)
    counts = trainable_counts(store.samples())
    moods = _mood_progress(counts)
    active = store.active_label()
    if active:
        return f"CALIBRATION IN PROGRESS: user is acting out '{active}'. {moods}"
    if config.personal_model_path.exists():
        return f"Labels from the user's PERSONAL model; % = its confidence. {moods}"
    return f"NO personal model yet (generic rules; often wrong for this user). {moods}"


def _mood_progress(counts: dict[str, int]) -> str:
    labels = list(CATEGORIES.values())
    active = [f"{lbl} {counts.get(lbl, 0)}" for lbl in labels if counts.get(lbl, 0) >= MIN_PER_CATEGORY_TO_TRAIN]
    learning = [f"{lbl} {counts.get(lbl, 0)}/{MIN_PER_CATEGORY_TO_TRAIN}"
                for lbl in labels if counts.get(lbl, 0) < MIN_PER_CATEGORY_TO_TRAIN]
    return f"Moods detected: {', '.join(active) or 'none'}. Still learning (never predicted yet): {', '.join(learning) or 'none'}."


def build_hook_output(config: VoiceMoodConfig, now: float) -> HookOutput | None:
    """Example: build_hook_output(VoiceMoodConfig(), time.time())"""
    phrases = collect_new_phrases(config, now)
    summary = summarize(phrases, now)
    if summary is None:
        return None
    save_last_prompt(config.last_prompt_path, phrases)
    return HookOutput(
        hookSpecificOutput=HookSpecificOutput(
            hookEventName="UserPromptSubmit", additionalContext=claude_context(phrases, summary, model_status(config))
        ),
        systemMessage=terminal_view(phrases, summary),
    )


def run_hook(config: VoiceMoodConfig) -> None:
    wait_until_idle(config)
    output = build_hook_output(config, time.time())
    if output is not None:
        print(json.dumps(output, ensure_ascii=False))
