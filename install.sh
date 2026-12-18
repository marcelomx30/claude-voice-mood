#!/usr/bin/env bash
# Installs the voice-mood service: Python env, models, CLI on PATH, systemd user unit.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNIT_DIR="$HOME/.config/systemd/user"

need() { command -v "$1" >/dev/null 2>&1 || { echo "✗ falta '$1': $2" >&2; exit 1; }; }
need uv "instale em https://docs.astral.sh/uv/"
need pw-dump "voice-mood detecta o /voice pelo PipeWire (Linux)"
need systemctl "o serviço roda como unidade systemd --user"
command -v notify-send >/dev/null 2>&1 || echo "! sem notify-send: funciona, mas sem notificações na tela"

echo "→ ambiente Python (torch CPU, emotion2vec, faster-whisper)…"
uv sync --project "$REPO" --no-dev

echo "→ baixando modelos (~900 MB, só na primeira vez)…"
uv run --project "$REPO" python - <<'PY'
from huggingface_hub import snapshot_download
from faster_whisper import WhisperModel
snapshot_download("emotion2vec/emotion2vec_plus_base")
WhisperModel("small", device="cpu", compute_type="int8")
PY

mkdir -p "$HOME/.local/bin" "$UNIT_DIR"
ln -sf "$REPO/.venv/bin/voice-mood" "$HOME/.local/bin/voice-mood"
sed "s|@REPO@|$REPO|g" "$REPO/systemd/voice-mood.service.in" > "$UNIT_DIR/voice-mood.service"
systemctl --user daemon-reload
systemctl --user enable --now voice-mood.service

cat <<MSG

✓ voice-mood instalado e rodando (systemctl --user status voice-mood).

Agora no Claude Code:
  /plugin marketplace add marcelomx30/claude-voice-mood
  /plugin install voice-mood@claude-voice-mood
  /voice            # e mude o idioma do ditado para pt em /config

Segure espaço, fale, solte, envie. 🎙
MSG
