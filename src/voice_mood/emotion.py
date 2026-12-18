"""Thin wrapper around emotion2vec (via FunASR) so the rest of the code never imports it.

emotion2vec_plus is trained on multilingual data (incl. non-English) and scores 9 classes:
angry, disgusted, fearful, happy, neutral, other, sad, surprised, unknown.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

EmotionScores = dict[str, float]


@dataclass(frozen=True)
class EmotionResult:
    scores: EmotionScores
    # 768-d utterance embedding: what the personal model is trained on.
    embedding: npt.NDArray[np.float32]


class EmotionClassifier(Protocol):
    def classify(self, audio: npt.NDArray[np.float32], sample_rate: int) -> EmotionResult: ...


def normalize_label(raw_label: str) -> str:
    """emotion2vec labels look like '生气/angry'; keep the English half.

    Example: normalize_label('生气/angry') == 'angry'
    """
    return raw_label.split("/")[-1].strip().lower()


class Emotion2VecClassifier:
    """Loads the model once (downloads ~400 MB from Hugging Face on first use) and reuses it."""

    def __init__(self, model_name: str) -> None:
        import contextlib
        import io

        from funasr import AutoModel  # heavy import, kept local so tests stay fast

        # FunASR prints ~10 harmless "miss key in ckpt" lines to stdout on load, which would
        # end up inside `analyze-file` output and the hook's JSON.
        with contextlib.redirect_stdout(io.StringIO()):
            self._model = AutoModel(
                model=model_name, hub="hf", disable_update=True, disable_pbar=True, disable_log=True
            )

    def classify(self, audio: npt.NDArray[np.float32], sample_rate: int) -> EmotionResult:
        result = self._model.generate(
            audio, fs=sample_rate, granularity="utterance", extract_embedding=True
        )
        if not result or "labels" not in result[0] or "feats" not in result[0]:
            raise RuntimeError(f"emotion2vec returned no labels/scores/feats, got {result!r:.200}")
        labels: list[str] = result[0]["labels"]
        scores: list[float] = result[0]["scores"]
        embedding = np.asarray(result[0]["feats"], dtype=np.float32).reshape(-1)
        named = {normalize_label(lbl): round(float(s), 3) for lbl, s in zip(labels, scores)}
        return EmotionResult(scores=named, embedding=embedding)
