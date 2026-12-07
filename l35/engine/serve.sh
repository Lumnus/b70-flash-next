#!/usr/bin/env bash
# serve.sh — start one preset of one model on the l35 engine.
#
#   l35/engine/serve.sh MODEL PRESET [extra vllm serve flags...]
#   l35/engine/serve.sh qwen38-flash-next qfn4-l35d8d-8
#   l35/engine/serve.sh qwen38-flash-next qfn2-l35s8d-8 --port 8001
#   l35/engine/serve.sh qwen38-27b q38-27b-l35-8
#   l35/engine/serve.sh qwen36-35b-a3b q36-35b-l35-8
#
#   MODEL   a directory under l35/models/ (qwen38-flash-next, qwen36-35b-a3b, qwen38-27b)
#   PRESET  a preset of that model: the .args/.env pair of that name in the model's directory
#
# Environment:
#   VENV             the Python environment of "Build and run" (default /opt/b70/venv)
#   VLLM_TREE        a checkout of Lumnus/vllm at l35; the engine runs from this source tree (default /opt/b70/vllm-l35)
#   COMPUTE_RUNTIME  a directory holding compute-runtime 26.40's libraries, put first on LD_LIBRARY_PATH (default: the system's)
#   MODEL_PATH       the weights (default: SERVE_WEIGHTS in the preset's .env)
#   DRY=1            print the command and exit
#
# The preset .env is sourced with `set -a` (no quotes, no expansion: docker --env-file format), the .args file gives one
# `--flag value` per line (comments and blank lines skipped), extra arguments are appended and win. The command runs from
# the kit root, so the chat-template paths in the .args files resolve. The venv's own oneAPI runtime comes before the system's
# on LD_LIBRARY_PATH (a mixed runtime crashes at exit).
set -euo pipefail
kit=$(cd "$(dirname "$0")/../.." && pwd)
[ $# -ge 2 ] || { sed -n 2,22p "$0"; exit 2; }
model=$1 preset=$2; shift 2
dir="$kit/l35/models/$model"
[ -f "$dir/$preset.args" ] && [ -f "$dir/$preset.env" ] || { echo "no preset $preset for $model (looked in $dir)" >&2; exit 2; }
user_path=${MODEL_PATH:-}
venv=${VENV:-/opt/b70/venv}
tree=${VLLM_TREE:-/opt/b70/vllm-l35}
[ -d "$tree/vllm" ] || { echo "VLLM_TREE=$tree is not a vLLM checkout" >&2; exit 2; }
args=()
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in ''|'#'*) continue ;; esac
  if [[ "$line" == --*' '* ]]; then args+=("${line%% *}" "${line#* }"); else args+=("$line"); fi
done < "$dir/$preset.args"
set -a; . "$dir/$preset.env"; set +a
path=${user_path:-${SERVE_WEIGHTS:-}}
unset SERVE_WEIGHTS
[ -n "$path" ] || { echo "set MODEL_PATH for $model" >&2; exit 2; }
export PYTHONPATH="$tree${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="${COMPUTE_RUNTIME:+$COMPUTE_RUNTIME:}$venv/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$kit"
cmd=("$venv/bin/python" -m vllm.entrypoints.cli.main serve "$path" "${args[@]}" "$@")
if [ "${DRY:-0}" = 1 ]; then printf '%q ' "${cmd[@]}"; echo; exit 0; fi
mkdir -p "${TMPDIR:-/tmp}" "${HF_HOME:-/tmp}" "${TRITON_CACHE_DIR:-/tmp}" "${VLLM_CACHE_ROOT:-/tmp}" "${XDG_CACHE_HOME:-/tmp}" \
  /cache/eplb /cache/ple /cache/expert-store 2>/dev/null || true
exec "${cmd[@]}"
