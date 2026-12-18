"""Local speech-to-text that cuts a whole dictation into sentences with timestamps.

Pause-based cutting failed (2026-12-18): the user doesn't pause between sentences, so
"calm" and "angry" sentences ended up in the same clip. Whisper's word timestamps +
punctuation give real sentence boundaries; each sentence's audio is analysed alone.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

SENTENCE_END = (".", "?", "!", "…")
# Shorter than this and the prosody/emotion numbers are noise; glue it to a neighbour.
MIN_SENTENCE_S = 0.6
# Whisper 'small' often drops punctuation in fast PT-BR speech; a gap between words this
# long is treated as a sentence break too (2026-12-18: "de boa de novo e agora animadão" merged).
PAUSE_BREAK_S = 0.45
# Punctuated PT-BR priming text: whisper imitates the style of its prompt, so this makes it
# punctuate, and teaches it the name "Claude" (it heard "crowd").
WHISPER_PRIMING = "Olá, Claude. Tudo bem? Agora eu tô falando calmo. Entendeu, rapaz? Beleza!"


@dataclass(frozen=True)
class WordStamp:
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class SentenceSpan:
    text: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


class SentenceTranscriber(Protocol):
    def sentences(self, audio: npt.NDArray[np.float32]) -> list[SentenceSpan]: ...


def _close(words: list[WordStamp]) -> SentenceSpan:
    return SentenceSpan(" ".join(w.text.strip() for w in words).strip(), words[0].start, words[-1].end)


def group_words_into_sentences(words: list[WordStamp]) -> list[SentenceSpan]:
    """Example: group_words_into_sentences([WordStamp('Oi.', 0, .5), WordStamp('Tudo?', .6, 1.2)])"""
    sentences: list[SentenceSpan] = []
    pending: list[WordStamp] = []
    for word in words:
        if pending and word.start - pending[-1].end >= PAUSE_BREAK_S:
            sentences.append(_close(pending))
            pending = []
        pending.append(word)
        if word.text.strip().endswith(SENTENCE_END):
            sentences.append(_close(pending))
            pending = []
    if pending:
        sentences.append(_close(pending))
    return merge_short_sentences(sentences)


def merge_short_sentences(sentences: list[SentenceSpan]) -> list[SentenceSpan]:
    merged: list[SentenceSpan] = []
    for sentence in sentences:
        if merged and (sentence.duration < MIN_SENTENCE_S or merged[-1].duration < MIN_SENTENCE_S):
            previous = merged.pop()
            sentence = SentenceSpan(f"{previous.text} {sentence.text}", previous.start, sentence.end)
        merged.append(sentence)
    return merged


class FasterWhisperTranscriber:
    """Example: FasterWhisperTranscriber('small', 'pt').sentences(audio_16k)"""

    def __init__(self, model_size: str, language: str) -> None:
        from faster_whisper import WhisperModel  # heavy import, kept local so tests stay fast

        self._model = WhisperModel(model_size, device="cpu", compute_type="int8")
        self._language = language

    def sentences(self, audio: npt.NDArray[np.float32]) -> list[SentenceSpan]:
        segments, _info = self._model.transcribe(
            audio, language=self._language, beam_size=1, vad_filter=True,
            word_timestamps=True, condition_on_previous_text=False,
            initial_prompt=WHISPER_PRIMING, hotwords="Claude",
        )
        words = [WordStamp(w.word, w.start, w.end) for seg in segments for w in (seg.words or [])]
        return group_words_into_sentences(words)
