import json
from pathlib import Path

import numpy as np

from fakes import (FakeEmotionClassifier, make_analyzer, FakeMic, FakePwGraph, FakeTranscriber, RecordingNotifier,
                   ScriptedWatcher, silence, tone)
from voice_mood.analyzer import UtteranceAnalyzer
from voice_mood.config import VoiceMoodConfig
from voice_mood.hook import build_hook_output
from voice_mood.listener import DictationListener
from voice_mood.mic_watch import ClaudeMicWatcher
from voice_mood.presentation import describe_z
from voice_mood.transcriber import SentenceSpan, WordStamp, group_words_into_sentences
from voice_mood.sessions import STATUS_IDLE, read_status


def _listener(tmp_path: Path, script: list[bool], angry: float) -> tuple[DictationListener, FakeMic, RecordingNotifier]:
    config = VoiceMoodConfig(state_dir=tmp_path, poll_interval_s=0.01)
    analyzer = make_analyzer(config, FakeEmotionClassifier({"angry": angry}))
    spans = [SentenceSpan("Tô calmo.", 1.0, 2.5), SentenceSpan("Caralho!", 3.5, 5.0)]
    audio = np.concatenate([silence(1), tone(200, 1.5), silence(1), tone(250, 1.5), silence(1)])
    mic, notifier = FakeMic(audio), RecordingNotifier()
    listener = DictationListener(config, ScriptedWatcher(script), analyzer, FakeTranscriber(spans), notifier, mic)
    return listener, mic, notifier


def test_watcher_sees_claude_capture_but_not_itself() -> None:
    assert ClaudeMicWatcher(FakePwGraph(["alsa_capture.claude"]), "python").is_dictating()
    assert not ClaudeMicWatcher(FakePwGraph(["alsa_capture.python3.12"]), "python").is_dictating()
    assert not ClaudeMicWatcher(FakePwGraph(["alsa_capture.firefox"]), "python").is_dictating()


def test_mic_stays_closed_when_not_dictating(tmp_path: Path) -> None:
    listener, mic, notifier = _listener(tmp_path, [False], angry=0.0)
    assert listener.run_once() is None
    assert mic.opened == 0 and notifier.sent == []


def test_dictation_records_each_phrase_and_notifies(tmp_path: Path) -> None:
    listener, mic, notifier = _listener(tmp_path, [True] + [True] * 3, angry=0.9)
    session = listener.run_once()
    assert session is not None and mic.opened == 1
    assert len(session["phrases"]) == 2
    assert [p["text"] for p in session["phrases"]] == ["Tô calmo.", "Caralho!"]
    assert notifier.sent[0][1].startswith("gravando")
    assert "puto" in notifier.sent[-1][0]
    assert read_status(tmp_path / "status.json") == STATUS_IDLE


def test_hook_attaches_phrases_once_then_stays_quiet(tmp_path: Path) -> None:
    listener, _, _ = _listener(tmp_path, [True, True], angry=0.9)
    session = listener.run_once()
    assert session is not None
    config = VoiceMoodConfig(state_dir=tmp_path)
    output = build_hook_output(config, session["ended"] + 1)
    assert output is not None
    assert '"Caralho!"' in output["hookSpecificOutput"]["additionalContext"]
    assert "puto" in output["systemMessage"]
    json.dumps(output)
    assert build_hook_output(config, session["ended"] + 5) is None


def test_hook_ignores_old_abandoned_dictation(tmp_path: Path) -> None:
    listener, _, _ = _listener(tmp_path, [True, True], angry=0.9)
    session = listener.run_once()
    assert session is not None
    assert build_hook_output(VoiceMoodConfig(state_dir=tmp_path), session["ended"] + 3600) is None


def test_describe_z_words() -> None:
    assert describe_z(2.3, "alto", "baixo") == "bem alto (+2.3σ)"
    assert describe_z(0.4, "alto", "baixo") == "normal"
    assert describe_z(-1.2, "alto", "baixo") == "baixo (-1.2σ)"


def test_watcher_sees_arecord_fallback_named_aplay() -> None:
    assert ClaudeMicWatcher(FakePwGraph(["alsa_capture.aplay"]), "python").is_dictating()


def test_words_are_grouped_by_punctuation() -> None:
    words = [WordStamp(" agora", 0.0, 0.4), WordStamp(" tô", 0.4, 0.6), WordStamp(" calmo.", 0.6, 1.2),
             WordStamp(" E", 1.3, 1.4), WordStamp(" agora", 1.4, 1.8), WordStamp(" puto!", 1.8, 2.6)]
    sentences = group_words_into_sentences(words)
    assert [s.text for s in sentences] == ["agora tô calmo.", "E agora puto!"]
    assert sentences[1].start == 1.3


def test_tiny_sentence_is_glued_to_previous() -> None:
    words = [WordStamp(" Tô", 0.0, 0.5), WordStamp(" calmo.", 0.5, 1.2), WordStamp(" Né?", 1.3, 1.6)]
    assert [s.text for s in group_words_into_sentences(words)] == ["Tô calmo. Né?"]


def test_long_pause_breaks_unpunctuated_sentence() -> None:
    words = [WordStamp(" tô", 0.0, 0.4), WordStamp(" de", 0.4, 0.6), WordStamp(" boa", 0.6, 1.0),
             WordStamp(" agora", 1.6, 2.0), WordStamp(" animadão", 2.0, 2.8)]
    assert [s.text for s in group_words_into_sentences(words)] == ["tô de boa", "agora animadão"]
