"""Human-readable renderings of phrase readings (PT-BR): notification, terminal, Claude context."""

from voice_mood.history import UtteranceRecord
from voice_mood.summary import MoodSummary

LABEL_EMOJI = {"puto": "😡", "frustrado": "😩", "ansioso": "😰", "agitado": "😤", "triste": "😢", "cansado": "😮‍💨",
               "animado": "😄", "calmo": "😌",
               "cansado/pra baixo": "😮‍💨"}  # label used before 2026-12-18, still in old history
MAX_TEXT_CHARS = 70


def describe_z(z: float, high: str, low: str) -> str:
    """Example: describe_z(2.1, 'alto', 'baixo') == 'bem alto (+2.1σ)'"""
    if z >= 2.0:
        return f"bem {high} ({z:+.1f}σ)"
    if z >= 1.0:
        return f"{high} ({z:+.1f}σ)"
    if z <= -1.0:
        return f"{low} ({z:+.1f}σ)"
    return "normal"


def _short(text: str) -> str:
    text = text or "(inaudível)"
    return text if len(text) <= MAX_TEXT_CHARS else text[: MAX_TEXT_CHARS - 1] + "…"


def phrase_line(index: int, phrase: UtteranceRecord) -> str:
    z = phrase["zscores"]
    emoji = LABEL_EMOJI.get(phrase["label"], "")
    tone = (f"volume {describe_z(z.get('loudness_db', 0.0), 'alto', 'baixo')}, "
            f"tom {describe_z(z.get('pitch_median_hz', 0.0), 'agudo', 'grave')}, "
            f"variação {describe_z(z.get('pitch_std_hz', 0.0), 'grande', 'monótona')}")
    angry = phrase["emotions"].get("angry", 0.0)
    return f'{index}. {emoji} {phrase["label"]}{_model_tag(phrase)} — "{_short(phrase["text"])}" · raiva {angry:.2f} · {tone}'


def _model_tag(phrase: UtteranceRecord) -> str:
    tag = f" ({phrase.get('confidence', 0.0):.0%})" if phrase.get("model") == "pessoal" else ""
    acted = phrase.get("calibration_label")
    return tag + (f" [calibração: {acted}]" if acted else "")


def notification_body(phrases: list[UtteranceRecord]) -> str:
    return "\n".join(phrase_line(i, p) for i, p in enumerate(phrases, 1))


def terminal_view(phrases: list[UtteranceRecord], summary: MoodSummary) -> str:
    head = f"{LABEL_EMOJI.get(summary['label'], '🎙')} voz: {summary['label']}"
    if summary["calibrating"]:
        head += " (calibrando: ainda aprendendo sua voz normal)"
    return head + "\n" + notification_body(phrases)


def claude_context(phrases: list[UtteranceRecord], summary: MoodSummary, model_status: str) -> str:
    calibration = (" Baseline still calibrating (<10 phrases): trust 'raiva' and the text, not volume/tom."
                   if summary["calibrating"] else "")
    return (
        "[voice-mood] Tone of the user's voice while dictating this prompt, phrase by phrase "
        "(local emotion2vec + prosody vs. the user's own normal voice; phrase text is a local "
        "re-transcription and may differ slightly from the prompt)." + calibration + "\n"
        f"{model_status}\n"
        f"Overall: {summary['label']}, peak raiva {summary['peak_angry']:.2f}.\n"
        + notification_body(phrases)
        + "\nUse the ler-sentimento skill to interpret this together with the prompt text."
    )
