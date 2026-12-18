from pathlib import Path

import numpy as np
import pytest

from fakes import FakeEmotionClassifier, make_analyzer, tone
from voice_mood.calibration import CalibrationSample, CalibrationStore, resolve_category
from voice_mood.config import VoiceMoodConfig
from voice_mood.hook import model_status
from voice_mood.personal_model import PersonalModel, train_personal_model

PROSODY = {"duration_s": 1.0, "loudness_db": -25.0, "pitch_median_hz": 130.0, "pitch_std_hz": 20.0,
           "voiced_ratio": 0.8, "onset_rate": 3.0}


def _sample(label: str, center: float, rng: np.random.Generator) -> CalibrationSample:
    embedding = (rng.normal(center, 0.3, 768)).tolist()
    loud = PROSODY | {"loudness_db": -25.0 + 10 * center}
    return CalibrationSample(ts=0.0, label=label, text="", embedding=embedding, prosody=loud, emotions={})


def _separable_samples(per_label: int) -> list[CalibrationSample]:
    rng = np.random.default_rng(0)
    centers = {"calmo": 0.0, "puto": 1.0, "animado": -1.0}
    return [_sample(label, c, rng) for label, c in centers.items() for _ in range(per_label)]


def test_unknown_category_lists_valid_ones() -> None:
    with pytest.raises(ValueError, match="calmo"):
        resolve_category("feliz")


def test_active_category_turns_phrases_into_samples(tmp_path: Path) -> None:
    config = VoiceMoodConfig(state_dir=tmp_path)
    store = CalibrationStore(config.calibration_state_path, config.calibration_samples_path)
    store.set_active("puto")
    record = make_analyzer(config, FakeEmotionClassifier({"angry": 0.9})).analyze(tone(200, 1.5), "porra!")
    assert record["calibration_label"] == "puto"
    assert store.counts()["puto"] == 1
    assert len(store.samples()[0]["embedding"]) == 768


def test_acted_anger_does_not_move_the_normal_voice_baseline(tmp_path: Path) -> None:
    config = VoiceMoodConfig(state_dir=tmp_path)
    CalibrationStore(config.calibration_state_path, config.calibration_samples_path).set_active("puto")
    make_analyzer(config, FakeEmotionClassifier({"angry": 0.9})).analyze(tone(200, 1.5), "porra!")
    assert not config.baseline_path.exists()


def test_training_refuses_with_too_few_samples(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="need"):
        train_personal_model(_separable_samples(2), tmp_path / "m.joblib")


def test_personal_model_learns_and_predicts(tmp_path: Path) -> None:
    path = tmp_path / "m.joblib"
    report = train_personal_model(_separable_samples(8), path)
    assert report.cv_accuracy >= 0.9
    prediction = PersonalModel(path).predict(np.full(768, 1.0, np.float32), PROSODY | {"loudness_db": -15.0})
    assert prediction is not None and prediction.label == "puto"


def test_no_model_file_means_no_personal_prediction(tmp_path: Path) -> None:
    assert PersonalModel(tmp_path / "missing.joblib").predict(np.zeros(768, np.float32), PROSODY) is None


def test_analyzer_switches_to_personal_model_once_trained(tmp_path: Path) -> None:
    config = VoiceMoodConfig(state_dir=tmp_path)
    train_personal_model(_separable_samples(8), config.personal_model_path)
    record = make_analyzer(config, FakeEmotionClassifier({"angry": 1.0})).analyze(tone(200, 1.5), "oi")
    assert record["model"] == "pessoal"
    assert record["label"] == "puto"
    assert "PERSONAL" in model_status(config)


def test_hook_status_reports_calibration_progress(tmp_path: Path) -> None:
    config = VoiceMoodConfig(state_dir=tmp_path)
    CalibrationStore(config.calibration_state_path, config.calibration_samples_path).set_active("calmo")
    assert "acting out 'calmo'" in model_status(config)


def test_tired_samples_are_trained_as_calm(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    samples = _separable_samples(6) + [_sample("cansado/pra baixo", 0.0, rng) for _ in range(6)]
    report = train_personal_model(samples, tmp_path / "m.joblib")
    assert report.labels == ["animado", "calmo", "puto"]
    assert report.samples == 24


def test_feedback_relabels_chosen_phrases_from_last_prompt(tmp_path: Path) -> None:
    from voice_mood.feedback import EmbeddingCache, apply_feedback, load_last_prompt, pick_phrases
    from voice_mood.hook import build_hook_output
    from voice_mood.sessions import DictationSession, append_session

    config = VoiceMoodConfig(state_dir=tmp_path)
    analyzer = make_analyzer(config, FakeEmotionClassifier({"angry": 0.9}))
    phrases = [analyzer.analyze(tone(200, 1.5), "que da hora!"), analyzer.analyze(tone(220, 1.5), "porra")]
    append_session(config.sessions_path, DictationSession(started=0, ended=phrases[-1]["ts"], phrases=phrases))
    assert build_hook_output(config, phrases[-1]["ts"] + 1) is not None
    store = CalibrationStore(config.calibration_state_path, config.calibration_samples_path)
    chosen = pick_phrases(load_last_prompt(config.last_prompt_path), [1])
    result = apply_feedback(EmbeddingCache(config.embedding_cache_path), store, chosen, "animado")
    assert result.labels == ["animado"]


def test_feedback_rejects_phrase_number_out_of_range() -> None:
    from voice_mood.feedback import DeliveredPhrase, pick_phrases

    with pytest.raises(ValueError, match="1..2"):
        pick_phrases([DeliveredPhrase(ts=1, label="calmo"), DeliveredPhrase(ts=2, label="puto")], [5])


def test_dictated_answer_keeps_the_questioned_prompt_as_previous(tmp_path: Path) -> None:
    from voice_mood.feedback import load_last_prompt, previous_prompt_path, save_last_prompt

    config = VoiceMoodConfig(state_dir=tmp_path)
    analyzer = make_analyzer(config, FakeEmotionClassifier({"angry": 0.9}))
    asked = analyzer.analyze(tone(200, 1.5), "que da hora!")
    answer = analyzer.analyze(tone(200, 1.5), "era animado")
    save_last_prompt(config.last_prompt_path, [asked])
    save_last_prompt(config.last_prompt_path, [answer])
    assert load_last_prompt(previous_prompt_path(config.last_prompt_path))[0]["ts"] == asked["ts"]


def test_new_mood_is_learning_until_five_samples(tmp_path: Path) -> None:
    config = VoiceMoodConfig(state_dir=tmp_path)
    store = CalibrationStore(config.calibration_state_path, config.calibration_samples_path)
    rng = np.random.default_rng(2)
    for sample in _separable_samples(6) + [_sample("triste", -2.0, rng) for _ in range(3)]:
        store.add_sample(sample["label"], "", np.asarray(sample["embedding"], np.float32), sample["prosody"], {})
    report = train_personal_model(store.samples(), config.personal_model_path)
    assert "triste" not in report.labels
    status = model_status(config)
    assert "triste 3/5" in status and "puto 6" in status
