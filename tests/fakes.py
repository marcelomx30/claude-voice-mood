import queue
from contextlib import AbstractContextManager

import numpy as np
import numpy.typing as npt

from voice_mood.emotion import EmotionResult
from voice_mood.transcriber import SentenceSpan

SR = 16_000


class FakeEmotionClassifier:
    """Returns fixed scores so analyzer tests don't load the 360 MB model."""

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.calls = 0

    def classify(self, audio: npt.NDArray[np.float32], sample_rate: int) -> EmotionResult:
        self.calls += 1
        # Embedding encodes the angry score so a personal model can learn from it.
        embedding = np.full(768, self.scores.get("angry", 0.0), dtype=np.float32)
        return EmotionResult(scores=self.scores, embedding=embedding)


class FakeTranscriber:
    """Returns fixed sentence spans instead of running whisper."""

    def __init__(self, spans: list[SentenceSpan]) -> None:
        self.spans = spans

    def sentences(self, audio: npt.NDArray[np.float32]) -> list[SentenceSpan]:
        return self.spans


def tone(hz: float, seconds: float, amplitude: float = 0.3) -> npt.NDArray[np.float32]:
    t = np.arange(int(SR * seconds)) / SR
    return (amplitude * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def silence(seconds: float) -> npt.NDArray[np.float32]:
    rng = np.random.default_rng(0)
    return (rng.normal(0, 1e-4, int(SR * seconds))).astype(np.float32)


class ScriptedWatcher:
    """is_dictating() answers from a script, then False forever."""

    def __init__(self, script: list[bool]) -> None:
        self.script = list(script)

    def is_dictating(self) -> bool:
        return self.script.pop(0) if self.script else False


class FakeMic:
    """open() hands back a queue preloaded with the given audio cut into frames."""

    def __init__(self, audio: npt.NDArray[np.float32], frame: int = 480) -> None:
        self.audio = audio
        self.frame = frame
        self.opened = 0

    def open(self) -> "AbstractContextManager[queue.Queue[npt.NDArray[np.float32]]]":
        import queue
        from contextlib import nullcontext

        self.opened += 1
        frames: queue.Queue[npt.NDArray[np.float32]] = queue.Queue()
        for start in range(0, self.audio.size - self.frame + 1, self.frame):
            frames.put(self.audio[start : start + self.frame])
        return nullcontext(frames)


class RecordingNotifier:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []

    def notify(self, title: str, body: str) -> None:
        self.sent.append((title, body))


class FakePwGraph:
    def __init__(self, node_names: list[str]) -> None:
        self.node_names = node_names

    def read_objects(self) -> list[dict[str, object]]:
        return [{"info": {"props": {"media.class": "Stream/Input/Audio", "node.name": n}}}
                for n in self.node_names]


def make_analyzer(config: "VoiceMoodConfig", classifier: FakeEmotionClassifier) -> "UtteranceAnalyzer":
    from voice_mood.analyzer import UtteranceAnalyzer
    from voice_mood.calibration import CalibrationStore
    from voice_mood.personal_model import PersonalModel

    store = CalibrationStore(config.calibration_state_path, config.calibration_samples_path)
    return UtteranceAnalyzer(config, classifier, store, PersonalModel(config.personal_model_path))
