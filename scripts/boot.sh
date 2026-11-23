#!/usr/bin/env bash
# Provision a fresh Google Colab GPU VM, bootstrap tmux + vLLM 0.34.0, and connect.
#
# Usage:
#   ./scripts/boot.sh [GPU] [SESSION_NAME] [--no-ssh]
#   ./scripts/boot.sh --gpu A100 --name a100-run [--no-ssh]
#
# Examples:
#   ./scripts/boot.sh                     # L4, session name 'kv-l4', opens colab ssh
#   ./scripts/boot.sh L4 vllm-dev         # L4, session name 'vllm-dev', opens colab ssh
#   ./scripts/boot.sh A100 a100-bench     # A100-40GB, session name 'a100-bench'
#   ./scripts/boot.sh --gpu L4 --no-ssh   # bootstrap only, stay in local shell
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU=""
NAME=""
OPEN_SSH=1

usage() {
  sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -g|--gpu)
      GPU="$2"; shift 2 ;;
    -s|-n|--name|--session)
      NAME="$2"; shift 2 ;;
    --no-ssh)
      OPEN_SSH=0; shift ;;
    -h|--help)
      usage; exit 0 ;;
    -*)
      echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    *)
      if [[ -z "$GPU" ]]; then
        GPU="$1"
      elif [[ -z "$NAME" ]]; then
        NAME="$1"
      else
        echo "Unexpected argument: $1" >&2; usage >&2; exit 2
      fi
      shift ;;
  esac
done

GPU="$(echo "${GPU:-L4}" | tr '[:lower:]' '[:upper:]')"
case "$GPU" in
  L4|A100|T4|CPU) ;;
  *)
    echo "Unsupported GPU '$GPU'. Use one of: L4, A100, T4, CPU." >&2
    exit 2 ;;
esac

if [[ -z "$NAME" ]]; then
  NAME="kv-$(echo "$GPU" | tr '[:upper:]' '[:lower:]')"
fi

echo "[boot] Creating Colab session '${NAME}' (${GPU})..."
if [[ "$GPU" == "CPU" ]]; then
  colab new -s "${NAME}"
else
  colab new -s "${NAME}" --gpu "${GPU}"
fi

echo "[boot] Uploading setup_colab.sh..."
colab upload -s "${NAME}" "${SCRIPT_DIR}/setup_colab.sh" /content/setup_colab.sh

echo "[boot] Bootstrapping tmux + vLLM 0.34.0 (takes ~45-60s)..."
colab exec -s "${NAME}" --timeout 300 <<'PYEOF'
import subprocess
r = subprocess.run(["bash", "/content/setup_colab.sh"], capture_output=True, text=True)
if r.stdout:
    print(r.stdout, end="")
if r.stderr:
    print(r.stderr, end="")
if r.returncode != 0:
    raise RuntimeError(f"setup_colab.sh failed with exit code {r.returncode}")
PYEOF

echo ""
colab status -s "${NAME}"
colab usage
echo ""
echo "[boot] Ready. Reminder: colab download raw logs BEFORE running: colab stop -s ${NAME}"

if [[ "$OPEN_SSH" -eq 1 ]]; then
  echo "[boot] Connecting via colab ssh -s ${NAME} (inside VM run: tmux new -s work)..."
  exec colab ssh -s "${NAME}"
fi
