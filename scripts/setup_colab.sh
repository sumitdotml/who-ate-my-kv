#!/usr/bin/env bash
# Idempotent bootstrap for a fresh Google Colab GPU VM (L4 or A100-40GB).
# Pins vLLM 0.34.0 in an isolated uv virtual environment so system Colab packages
# stay untouched and every fresh VM reproduces the exact same environment.
set -euo pipefail

VENV_DIR="${VENV_DIR:-/content/vllm-venv}"
VLLM_VERSION="${VLLM_VERSION:-0.34.0}"

t0=$(date +%s)

echo "[setup] Configuring tmux (Ctrl-s prefix, 1-based windows/panes)..."
cat <<'TMUXEOF' > /root/.tmux.conf
unbind C-b
set -g prefix C-s
bind C-s send-prefix
set -g base-index 1
setw -g pane-base-index 1
set -g renumber-windows on
set -g mouse on
set -g status-bg black
set -g status-fg white
set -g history-limit 50000
TMUXEOF
if ! grep -q "stty -ixon" /root/.bashrc 2>/dev/null; then
  echo '[[ $- == *i* ]] && stty -ixon 2>/dev/null || true' >> /root/.bashrc
fi

echo "[setup] Creating uv venv at ${VENV_DIR}..."
uv venv --clear "${VENV_DIR}"

echo "[setup] Installing vllm==${VLLM_VERSION} + httpx..."
uv pip install \
  --python "${VENV_DIR}/bin/python" \
  --torch-backend=auto \
  "vllm==${VLLM_VERSION}" \
  "httpx>=0.27"

echo "[setup] Verifying versions..."
"${VENV_DIR}/bin/python" - <<'PY'
import torch, transformers, vllm
print(f"vllm         : {vllm.__version__}")
print(f"torch        : {torch.__version__} (cuda={torch.version.cuda}, avail={torch.cuda.is_available()})")
if torch.cuda.is_available():
    print(f"gpu          : {torch.cuda.get_device_name(0)}")
print(f"transformers : {transformers.__version__}")
PY

t1=$(date +%s)
echo "[setup] Done in $((t1 - t0))s."
