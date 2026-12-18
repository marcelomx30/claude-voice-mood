from pathlib import Path

import numpy as np

from fakes import FakeEmotionClassifier, FakeTranscriber, silence, tone
from voice_mood.file_analysis import analyze_audio
from voice_mood.transcriber import SentenceSpan


def test_file_analysis_uses_speakers_own_baseline_and_writes_nothing(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("HOME", str(tmp_path))
    quiet = [tone(150, 1.0, amplitude=0.05) for _ in range(5)]
    t = np.arange(16_000) / 16_000
    # A real shout wobbles in pitch; a pure tone would read as "monotone" and cancel the loudness.
    shout = (0.6 * np.sin(2 * np.pi * (300 * t + 8 * np.sin(2 * np.pi * 4 * t)))).astype(np.float32)
    parts = [x for pair in zip(quiet, [silence(0.5)] * 5) for x in pair] + [shout]
    audio = np.concatenate(parts)
    spans = [SentenceSpan(f"frase {i}.", i * 1.5, i * 1.5 + 1.0) for i in range(6)]
    records = analyze_audio(audio, 16_000, FakeTranscriber(spans), FakeEmotionClassifier({"angry": 0.3}))
    assert len(records) == 6
    assert records[-1]["zscores"]["loudness_db"] > 1.5
    assert records[-1]["label"] == "puto"  # angry 0.3 + raised voice vs the speaker's own baseline
    assert not (tmp_path / ".local").exists()
