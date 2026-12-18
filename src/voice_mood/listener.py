"""Idle until Claude Code's /voice opens the mic; record the whole dictation; then cut it
into sentences (whisper timestamps + punctuation) and analyse each sentence's audio.

The mic is only opened by voice-mood while a dictation is in progress, so nothing is
heard between prompts (calls, videos, other people).
"""

import queue
import time
from contextlib import AbstractContextManager
from typing import Protocol

import numpy as np
import numpy.typing as npt

from voice_mood.analyzer import UtteranceAnalyzer
from voice_mood.config import VoiceMoodConfig
from voice_mood.history import UtteranceRecord
from voice_mood.logging_json import log_event
from voice_mood.mic_watch import ClaudeMicWatcher
from voice_mood.notifier import MoodNotifier
from voice_mood.presentation import LABEL_EMOJI, notification_body
from voice_mood.sessions import STATUS_BUSY, STATUS_IDLE, DictationSession, append_session, write_status
from voice_mood.summary import summarize
from voice_mood.transcriber import SentenceSpan, SentenceTranscriber

Audio = npt.NDArray[np.float32]
FrameQueue = queue.Queue[Audio]
# Two quiet polls in a row (≈0.5 s) before we call the dictation over.
STOP_CONFIRMATIONS = 2
# Whisper timestamps are a bit tight; pad each sentence so its first/last syllable survives.
SLICE_PAD_S = 0.1


class MicSource(Protocol):
    def open(self) -> AbstractContextManager[FrameQueue]: ...


def slice_sentence(audio: Audio, span: SentenceSpan, sample_rate: int) -> Audio:
    """Example: slice_sentence(audio, SentenceSpan('Oi.', 1.0, 1.8), 16000)"""
    start = max(0, int((span.start - SLICE_PAD_S) * sample_rate))
    end = min(audio.size, int((span.end + SLICE_PAD_S) * sample_rate))
    return audio[start:end]


class DictationListener:
    """Example: DictationListener(config, watcher, analyzer, transcriber, notifier, mic).run_forever()"""

    def __init__(self, config: VoiceMoodConfig, watcher: ClaudeMicWatcher, analyzer: UtteranceAnalyzer,
                 transcriber: SentenceTranscriber, notifier: MoodNotifier, mic: MicSource) -> None:
        self._config = config
        self._watcher = watcher
        self._analyzer = analyzer
        self._transcriber = transcriber
        self._notifier = notifier
        self._mic = mic

    def run_forever(self) -> None:
        write_status(self._config.status_path, STATUS_IDLE)
        log_event("waiting_for_dictation")
        while True:
            self.run_once()

    def run_once(self) -> DictationSession | None:
        if not self._safe_is_dictating():
            time.sleep(self._config.poll_interval_s)
            return None
        return self.record_session()

    def record_session(self) -> DictationSession:
        write_status(self._config.status_path, STATUS_BUSY)
        self._notifier.notify("🎙 voice-mood", "gravando o tom da sua voz…")
        started = time.time()
        try:
            phrases = self._analyze_sentences(self._record_until_released())
            session = DictationSession(started=started, ended=time.time(), phrases=phrases)
            append_session(self._config.sessions_path, session)
        finally:
            write_status(self._config.status_path, STATUS_IDLE)
        self._announce(session)
        return session

    def _record_until_released(self) -> Audio:
        chunks: list[Audio] = []
        with self._mic.open() as frames:
            quiet_polls = 0
            while quiet_polls < STOP_CONFIRMATIONS:
                self._drain(frames, chunks)
                quiet_polls = 0 if self._safe_is_dictating() else quiet_polls + 1
            self._drain(frames, chunks)
        return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)

    def _drain(self, frames: FrameQueue, chunks: list[Audio]) -> None:
        deadline = time.monotonic() + self._config.poll_interval_s
        while time.monotonic() < deadline:
            try:
                chunks.append(frames.get(timeout=0.05))
            except queue.Empty:
                continue

    def _analyze_sentences(self, audio: Audio) -> list[UtteranceRecord]:
        if audio.size < self._config.sample_rate * 0.5:
            return []
        phrases: list[UtteranceRecord] = []
        for span in self._transcriber.sentences(audio):
            record = self._safe_analyze(slice_sentence(audio, span, self._config.sample_rate), span.text)
            if record is not None:
                phrases.append(record)
        return phrases

    def _safe_analyze(self, clip: Audio, text: str) -> UtteranceRecord | None:
        try:
            record = self._analyzer.analyze(clip, text)
        except Exception as exc:  # one bad clip must not lose the whole dictation
            log_event("analyze_failed", error=repr(exc), samples=int(clip.size), text=text)
            return None
        log_event("phrase", label=record["label"], text=text, angry=record["emotions"].get("angry"))
        return record

    def _safe_is_dictating(self) -> bool:
        try:
            return self._watcher.is_dictating()
        except Exception as exc:  # pw-dump hiccup: treat as "not dictating", retry next poll
            log_event("mic_watch_failed", error=repr(exc))
            return False

    def _announce(self, session: DictationSession) -> None:
        phrases = session["phrases"]
        if not phrases:
            self._notifier.notify("🎙 voice-mood", "não captei nenhuma frase")
            return
        summary = summarize(phrases, time.time())
        headline = summary["label"] if summary else "calmo"
        self._notifier.notify(f"{LABEL_EMOJI.get(headline, '🎙')} voice-mood: {headline}", notification_body(phrases))
