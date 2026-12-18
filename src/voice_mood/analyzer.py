"""One utterance in, one UtteranceRecord out (and the baseline nudged).

Labels come from the personal model when one has been trained (calibrate train),
otherwise from the fixed rules in mood.py.
"""

import time

import numpy as np
import numpy.typing as npt

from voice_mood.baseline import load_baseline, save_baseline
from voice_mood.calibration import CalibrationStore
from voice_mood.config import VoiceMoodConfig
from voice_mood.emotion import EmotionClassifier, EmotionResult
from voice_mood.feedback import EmbeddingCache
from voice_mood.history import UtteranceRecord, append_record
from voice_mood.mood import arousal_from_z, classify_mood
from voice_mood.personal_model import PersonalModel
from voice_mood.prosody import extract_prosody

MODEL_PERSONAL = "pessoal"
MODEL_RULES = "regras"


class UtteranceAnalyzer:
    """Example: UtteranceAnalyzer(config, classifier, calibration_store, personal_model).analyze(audio, "texto")"""

    def __init__(self, config: VoiceMoodConfig, classifier: EmotionClassifier,
                 calibration: CalibrationStore, personal: PersonalModel) -> None:
        self._config = config
        self._classifier = classifier
        self._calibration = calibration
        self._personal = personal
        self._embeddings = EmbeddingCache(config.embedding_cache_path)
        self._baseline = load_baseline(config.baseline_path)

    def analyze(self, audio: npt.NDArray[np.float32], text: str) -> UtteranceRecord:
        prosody = extract_prosody(audio, self._config.sample_rate).as_dict()
        emotion = self._classifier.classify(audio, self._config.sample_rate)
        # z-scores against the baseline *before* this utterance is folded in.
        zscores = self._baseline.zscores(prosody)
        calibration_label = self._record_calibration(emotion, prosody, text)
        record = self._label(emotion, prosody, zscores, text)
        record["calibration_label"] = calibration_label
        self._update_baseline(prosody, calibration_label)
        append_record(self._config.history_path, record)
        self._embeddings.add(record, emotion.embedding)
        return record

    def _label(self, emotion: EmotionResult, prosody: dict[str, float],
               zscores: dict[str, float], text: str) -> UtteranceRecord:
        warming_up = self._baseline.samples < self._config.warmup_utterances
        mood = classify_mood(emotion.scores, arousal_from_z(zscores), warming_up)
        personal = self._personal.predict(emotion.embedding, prosody)
        return UtteranceRecord(
            ts=round(time.time(), 2), text=text, emotions=emotion.scores, prosody=prosody,
            zscores=zscores, arousal_z=mood.arousal_z,
            label=personal.label if personal else mood.label,
            model=MODEL_PERSONAL if personal else MODEL_RULES,
            confidence=personal.confidence if personal else 0.0,
            calibrating=warming_up and personal is None, calibration_label=None,
        )

    def _record_calibration(self, emotion: EmotionResult, prosody: dict[str, float], text: str) -> str | None:
        label = self._calibration.active_label()
        if label is not None:
            self._calibration.add_sample(label, text, emotion.embedding, prosody, emotion.scores)
        return label

    def _update_baseline(self, prosody: dict[str, float], calibration_label: str | None) -> None:
        # Acted anger/tiredness must not shift what "normal voice" means.
        if calibration_label not in (None, "calmo"):
            return
        self._baseline.update(prosody, self._config.baseline_max_n)
        save_baseline(self._config.baseline_path, self._baseline)
