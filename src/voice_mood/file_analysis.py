"""Analyse a recorded file (a video's audio, a voice note) sentence by sentence, in isolation.

Someone else's voice must not touch the user's state: no personal model (it knows only
the user's voice), no shared baseline/history/embedding cache. Instead the speaker is
compared with *their own* average over the file — two passes: prosody of every
sentence first, then z-scores against that file-level baseline.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from voice_mood.baseline import VoiceBaseline
from voice_mood.emotion import EmotionClassifier
from voice_mood.history import UtteranceRecord
from voice_mood.listener import slice_sentence
from voice_mood.mood import arousal_from_z, classify_mood
from voice_mood.prosody import extract_prosody
from voice_mood.transcriber import SentenceSpan, SentenceTranscriber

Audio = npt.NDArray[np.float32]
# Below this many sentences a file-level baseline is meaningless; fall back to raw emotion scores.
MIN_SENTENCES_FOR_BASELINE = 5


@dataclass(frozen=True)
class MeasuredSentence:
    span: SentenceSpan
    prosody: dict[str, float]
    emotions: dict[str, float]


def load_audio(path: Path, sample_rate: int, start_s: float, max_s: float | None) -> Audio:
    """Decodes any audio/video file via ffmpeg (libsndfile can't read m4a/mp4).

    Example: load_audio(Path('clip.m4a'), 16000, 30.0, 120.0)
    """
    import subprocess

    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", str(start_s), "-i", str(path)]
    if max_s is not None:
        command += ["-t", str(max_s)]
    command += ["-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-"]
    decoded = subprocess.run(command, capture_output=True, check=False)
    if decoded.returncode != 0:
        raise ValueError(f"ffmpeg could not decode {path}: {decoded.stderr.decode(errors='replace')[:300]}")
    audio = np.frombuffer(decoded.stdout, dtype=np.float32)
    if audio.size == 0:
        raise ValueError(f"no audio decoded from {path} (start={start_s}s, max={max_s}s)")
    return audio.copy()


def _measure(audio: Audio, span: SentenceSpan, sample_rate: int, classifier: EmotionClassifier) -> MeasuredSentence:
    clip = slice_sentence(audio, span, sample_rate)
    return MeasuredSentence(span, extract_prosody(clip, sample_rate).as_dict(),
                            classifier.classify(clip, sample_rate).scores)


def _file_baseline(measured: list[MeasuredSentence]) -> VoiceBaseline:
    baseline = VoiceBaseline()
    for sentence in measured:
        baseline.update(sentence.prosody, max_n=10_000)
    return baseline


def _to_record(sentence: MeasuredSentence, baseline: VoiceBaseline, use_baseline: bool) -> UtteranceRecord:
    zscores = baseline.zscores(sentence.prosody)
    mood = classify_mood(sentence.emotions, arousal_from_z(zscores), calibrating=not use_baseline)
    return UtteranceRecord(ts=round(sentence.span.start, 1), text=sentence.span.text, emotions=sentence.emotions,
                           prosody=sentence.prosody, zscores=zscores, arousal_z=mood.arousal_z, label=mood.label,
                           model="regras", confidence=0.0, calibrating=not use_baseline, calibration_label=None)


def analyze_audio(audio: Audio, sample_rate: int, transcriber: SentenceTranscriber,
                  classifier: EmotionClassifier) -> list[UtteranceRecord]:
    """Records whose `ts` is the sentence start (seconds into the audio). Writes nothing to disk."""
    measured = [_measure(audio, span, sample_rate, classifier) for span in transcriber.sentences(audio)]
    use_baseline = len(measured) >= MIN_SENTENCES_FOR_BASELINE
    baseline = _file_baseline(measured)
    return [_to_record(sentence, baseline, use_baseline) for sentence in measured]
