from pathlib import Path

from fakes import FakeEmotionClassifier, make_analyzer, tone
from voice_mood.analyzer import UtteranceAnalyzer
from voice_mood.config import VoiceMoodConfig
from voice_mood.history import UtteranceRecord, read_recent
from voice_mood.summary import summarize


def _record(ts: float, label: str, angry: float = 0.0, arousal: float = 0.0) -> UtteranceRecord:
    return UtteranceRecord(ts=ts, text="", emotions={"angry": angry}, prosody={}, zscores={},
                           arousal_z=arousal, label=label, model="regras", confidence=0.0,
                           calibrating=False, calibration_label=None)


def test_analyzer_writes_history_and_baseline(tmp_path: Path) -> None:
    config = VoiceMoodConfig(state_dir=tmp_path)
    analyzer = make_analyzer(config, FakeEmotionClassifier({"angry": 0.8, "neutral": 0.1}))
    record = analyzer.analyze(tone(200, 1.5), "porra")
    assert record["label"] == "puto"
    assert record["text"] == "porra"
    assert record["calibrating"] is True
    assert len(read_recent(config.history_path, 60)) == 1
    assert config.baseline_path.exists()


def test_read_recent_drops_old_records(tmp_path: Path) -> None:
    from voice_mood.history import append_record

    path = tmp_path / "h.jsonl"
    append_record(path, _record(1000.0, "calmo"))
    append_record(path, _record(1170.0, "puto"))
    assert [r["label"] for r in read_recent(path, 60, now=1200.0)] == ["puto"]


def test_summary_headline_is_worst_frequent_label() -> None:
    records = [_record(1, "calmo"), _record(2, "puto", 0.7, 2.0), _record(3, "puto", 0.6, 1.5)]
    summary = summarize(records, now=10)
    assert summary is not None
    assert summary["label"] == "puto"
    assert summary["peak_angry"] == 0.7


def test_single_loud_blip_does_not_mark_message_puto() -> None:
    records = [_record(i, "calmo") for i in range(6)] + [_record(7, "puto", 0.6)]
    summary = summarize(records, now=10)
    assert summary is not None
    assert summary["label"] == "calmo"


def test_summary_of_nothing_is_none() -> None:
    assert summarize([], now=0) is None


def test_one_certain_shout_is_the_headline() -> None:
    records = [_record(i, "calmo") for i in range(4)] + [_record(5, "puto", 1.0)]
    summary = summarize(records, now=10)
    assert summary is not None
    assert summary["label"] == "puto"
