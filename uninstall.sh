#!/usr/bin/env bash
# Stops and removes the service. Learned data stays in ~/.local/state/voice-mood (delete it by hand).
set -euo pipefail
systemctl --user disable --now voice-mood.service 2>/dev/null || true
rm -f "$HOME/.config/systemd/user/voice-mood.service" "$HOME/.local/bin/voice-mood"
systemctl --user daemon-reload
echo "✓ removido. Seus dados (modelo pessoal, histórico) continuam em ~/.local/state/voice-mood"
echo "  No Claude Code: /plugin uninstall voice-mood@claude-voice-mood"
