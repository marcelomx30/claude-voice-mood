"""voice-mood listen   → wait for Claude Code /voice dictation; record + analyse only then.
voice-mood hook     → Claude Code UserPromptSubmit hook (prints JSON, or nothing).
voice-mood summary  → print JSON about the last N seconds of analysed phrases.
voice-mood feedback <calmo|animado|puto|certo> [--frases 1,3] → learn from a correction.
voice-mood calibrate status|set <categoria>|stop|train|reset → personal model calibration."""

import argparse
import json
import queue
import time
from dataclasses import asdict
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import numpy.typing as npt

from voice_mood.calibration import CATEGORIES, TARGET_PER_CATEGORY, CalibrationStore
from voice_mood.config import VoiceMoodConfig
from voice_mood.history import read_recent
from voice_mood.logging_json import log_event
from voice_mood.summary import summarize


class SoundDeviceMic:
    """Opens the default mic only for the duration of the `with` block."""

    def __init__(self, config: VoiceMoodConfig) -> None:
        self._config = config

    @contextmanager
    def open(self) -> Iterator[queue.Queue[npt.NDArray[np.float32]]]:
        import sounddevice as sd

        frames: queue.Queue[npt.NDArray[np.float32]] = queue.Queue()

        def on_audio(indata: npt.NDArray[np.float32], _n: int, _t: object, status: object) -> None:
            if status:
                log_event("audio_status", status=str(status))
            frames.put(indata[:, 0].copy())

        with sd.InputStream(samplerate=self._config.sample_rate, channels=1, dtype="float32",
                            blocksize=self._config.frame_samples, callback=on_audio):
            yield frames


def run_listener(config: VoiceMoodConfig) -> None:
    from voice_mood.analyzer import UtteranceAnalyzer
    from voice_mood.emotion import Emotion2VecClassifier
    from voice_mood.listener import DictationListener
    from voice_mood.mic_watch import ClaudeMicWatcher, PwDumpReader
    from voice_mood.notifier import NotifySendNotifier
    from voice_mood.personal_model import PersonalModel
    from voice_mood.transcriber import FasterWhisperTranscriber

    analyzer = UtteranceAnalyzer(config, Emotion2VecClassifier(config.emotion_model),
                                 _calibration_store(config), PersonalModel(config.personal_model_path))
    transcriber = FasterWhisperTranscriber(config.whisper_model, config.language)
    watcher = ClaudeMicWatcher(PwDumpReader(), config.own_process)
    listener = DictationListener(config, watcher, analyzer, transcriber, NotifySendNotifier(), SoundDeviceMic(config))
    listener.run_forever()


def _calibration_store(config: VoiceMoodConfig) -> "CalibrationStore":
    return CalibrationStore(config.calibration_state_path, config.calibration_samples_path)


def run_calibrate(config: VoiceMoodConfig, action: str, category: str | None) -> None:
    store = _calibration_store(config)
    if action == "set":
        store.set_active(category)
    elif action == "stop":
        store.set_active(None)
    elif action == "reset":
        store.reset()
        config.personal_model_path.unlink(missing_ok=True)
    elif action == "train":
        from voice_mood.personal_model import train_personal_model

        store.set_active(None)
        print(json.dumps(asdict(train_personal_model(store.samples(), config.personal_model_path)),
                         ensure_ascii=False, indent=2))
        return
    print(json.dumps({"active": store.active_label(), "counts": store.counts(),
                      "target_per_category": TARGET_PER_CATEGORY,
                      "personal_model": config.personal_model_path.exists()}, ensure_ascii=False, indent=2))


def run_feedback(config: VoiceMoodConfig, verdict: str, numbers: list[int] | None, previous: bool) -> None:
    from voice_mood.feedback import (EmbeddingCache, apply_feedback, load_last_prompt, pick_phrases,
                                     previous_prompt_path)
    from voice_mood.personal_model import train_personal_model

    target = previous_prompt_path(config.last_prompt_path) if previous else config.last_prompt_path
    chosen = pick_phrases(load_last_prompt(target), numbers)
    store = _calibration_store(config)
    result = apply_feedback(EmbeddingCache(config.embedding_cache_path), store, chosen,
                            None if verdict == "certo" else verdict)
    output: dict[str, object] = {"added": result.added, "labels": result.labels, "counts": store.counts()}
    try:
        report = train_personal_model(store.samples(), config.personal_model_path)
        output["retrained_cv_accuracy"] = report.cv_accuracy
    except ValueError as exc:  # not enough samples yet; keep collecting
        output["retrained"] = f"not yet: {exc}"
    print(json.dumps(output, ensure_ascii=False, indent=2))


def run_analyze_file(config: VoiceMoodConfig, path: str, start_s: float, max_s: float | None) -> None:
    from pathlib import Path

    from voice_mood.emotion import Emotion2VecClassifier
    from voice_mood.file_analysis import analyze_audio, load_audio
    from voice_mood.presentation import phrase_line
    from voice_mood.transcriber import FasterWhisperTranscriber

    audio = load_audio(Path(path), config.sample_rate, start_s, max_s)
    records = analyze_audio(audio, config.sample_rate,
                            FasterWhisperTranscriber(config.whisper_model, config.language),
                            Emotion2VecClassifier(config.emotion_model))
    for index, record in enumerate(records, 1):
        minute, second = divmod(int(start_s + record["ts"]), 60)
        print(f"[{minute:02d}:{second:02d}] {phrase_line(index, record)}")
    summary = summarize(records, now=records[-1]["ts"]) if records else None
    if summary:
        print(json.dumps({"label_counts": summary["label_counts"], "peak_angry": summary["peak_angry"]},
                         ensure_ascii=False))


def print_summary(config: VoiceMoodConfig, window_s: float) -> None:
    now = time.time()
    summary = summarize(read_recent(config.history_path, window_s, now), now)
    if summary is None:
        print(json.dumps({"utterances": 0, "note": f"nenhuma fala nos últimos {window_s:.0f}s"}))
        return
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="voice-mood")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("listen")
    sub.add_parser("hook")
    summary_cmd = sub.add_parser("summary")
    summary_cmd.add_argument("--seconds", type=float, default=180.0)
    calibrate_cmd = sub.add_parser("calibrate", help="status | set <categoria> | stop | train | reset")
    calibrate_cmd.add_argument("action", choices=["status", "set", "stop", "train", "reset"])
    calibrate_cmd.add_argument("category", nargs="?", choices=sorted(CATEGORIES))
    feedback_cmd = sub.add_parser("feedback", help="correct the last dictated prompt's labels and retrain")
    feedback_cmd.add_argument("verdict", choices=[*sorted(CATEGORIES), "certo"])
    feedback_cmd.add_argument("--frases", type=lambda v: [int(n) for n in v.split(",")], default=None,
                              help="1-based phrase numbers as shown, e.g. 1,3 (default: all)")
    feedback_cmd.add_argument("--anterior", action="store_true",
                              help="target the dictated prompt before the last (answer was dictated)")
    file_cmd = sub.add_parser("analyze-file", help="analyse any audio/video file in isolation (no state touched)")
    file_cmd.add_argument("path")
    file_cmd.add_argument("--start", type=float, default=0.0, help="seconds to skip")
    file_cmd.add_argument("--max-seconds", type=float, default=None)
    args = parser.parse_args()
    config = VoiceMoodConfig()
    if args.command == "listen":
        run_listener(config)
    elif args.command == "calibrate":
        if args.action == "set" and not args.category:
            parser.error(f"calibrate set needs a category: {sorted(CATEGORIES)}")
        run_calibrate(config, args.action, args.category)
    elif args.command == "analyze-file":
        run_analyze_file(config, args.path, args.start, args.max_seconds)
    elif args.command == "feedback":
        run_feedback(config, args.verdict, args.frases, args.anterior)
    elif args.command == "hook":
        from voice_mood.hook import run_hook

        run_hook(config)
    else:
        print_summary(config, args.seconds)


if __name__ == "__main__":
    main()
