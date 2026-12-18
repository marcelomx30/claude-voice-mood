"""Paths and tunables shared by the listener and the summary command."""

from dataclasses import dataclass, field
from pathlib import Path


def _default_state_dir() -> Path:
    return Path.home() / ".local" / "state" / "voice-mood"


@dataclass(frozen=True)
class VoiceMoodConfig:
    """Everything the tracker needs to know; override fields in tests.

    Example: VoiceMoodConfig(state_dir=tmp_path)
    """

    state_dir: Path = field(default_factory=_default_state_dir)
    sample_rate: int = 16_000
    frame_ms: int = 30
    emotion_model: str = "emotion2vec/emotion2vec_plus_base"
    # Baseline z-scores are unreliable until we have heard this many utterances.
    warmup_utterances: int = 10
    # Caps Welford's n so the baseline keeps adapting (≈ exponential forgetting).
    baseline_max_n: int = 200
    whisper_model: str = "small"
    language: str = "pt"
    # How often we ask PipeWire whether Claude Code's /voice has the mic open.
    poll_interval_s: float = 0.25
    # Our own capture stream shows up as alsa_capture.python3.x; don't mistake it for Claude.
    own_process: str = "python"
    # Whole dictation is transcribed + analysed after release; the prompt hook waits for it.
    hook_wait_s: float = 20.0

    @property
    def frame_samples(self) -> int:
        return self.sample_rate * self.frame_ms // 1000

    @property
    def history_path(self) -> Path:
        return self.state_dir / "history.jsonl"

    @property
    def baseline_path(self) -> Path:
        return self.state_dir / "baseline.json"

    @property
    def sessions_path(self) -> Path:
        return self.state_dir / "sessions.jsonl"

    @property
    def status_path(self) -> Path:
        return self.state_dir / "status.json"

    @property
    def calibration_state_path(self) -> Path:
        return self.state_dir / "calibration_state.json"

    @property
    def calibration_samples_path(self) -> Path:
        return self.state_dir / "calibration_samples.jsonl"

    @property
    def personal_model_path(self) -> Path:
        return self.state_dir / "personal_model.joblib"

    @property
    def embedding_cache_path(self) -> Path:
        return self.state_dir / "recent_embeddings.jsonl"

    @property
    def last_prompt_path(self) -> Path:
        # Phrases the hook last showed, numbered as the user saw them (for feedback).
        return self.state_dir / "last_prompt.json"

    @property
    def cursor_path(self) -> Path:
        # Timestamp of the last prompt the hook annotated; later sessions are "new".
        return self.state_dir / "hook_cursor"
