#!/usr/bin/env bash
# Run stock Dynamo disagg_same_gpu on a single local GPU (no conditional PD).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DYNAMO="$ROOT/dynamo"

if [[ ! -d "$DYNAMO" ]]; then
  echo "Missing dynamo/ clone at $DYNAMO" >&2
  exit 1
fi

# Required for local single-machine runs (launch script default is etcd).
export DYN_DISCOVERY_BACKEND="${DYN_DISCOVERY_BACKEND:-file}"

# RTX 4060 Laptop (8 GiB): defaults are tight but profiled at ~7.3 GiB for Qwen3-0.6B.
# Lower these if you hit OOM.
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"
export DEFAULT_KV_CACHE_BYTES="${DEFAULT_KV_CACHE_BYTES:-512000000}"

echo "Discovery: $DYN_DISCOVERY_BACKEND"
echo "Max model len: $MAX_MODEL_LEN"
echo "KV cache bytes/worker: $DEFAULT_KV_CACHE_BYTES"
echo ""
echo "Make sure ai-dynamo[vllm] is installed first:"
echo "  source /home/raksh/projects/venv/bin/activate"
echo "  pip install --pre 'ai-dynamo[vllm]'"
echo ""

cd "$DYNAMO"
exec bash examples/backends/vllm/launch/disagg_same_gpu.sh "$@"
