#!/usr/bin/env bash
# Apply bench/configs/default.json thresholds as Dynamo env vars for --conditional-pd.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${1:-$ROOT/bench/configs/default.json}"

python3 - "$CONFIG" <<'PY'
import json
import os
import sys

cfg = json.load(open(sys.argv[1]))
os.environ["DYN_CONDITIONAL_PD"] = "1"
os.environ["DYN_CONDITIONAL_PD_MIN_UNCACHED_FOR_REMOTE"] = str(
    cfg.get("min_uncached_for_remote", 64)
)
if cfg.get("force_remote_above_uncached") is not None:
    os.environ["DYN_CONDITIONAL_PD_FORCE_REMOTE_ABOVE_UNCACHED"] = str(
        cfg["force_remote_above_uncached"]
    )
if cfg.get("min_kv_hit_ratio_for_local") is not None:
    os.environ["DYN_CONDITIONAL_PD_MIN_KV_HIT_RATIO_FOR_LOCAL"] = str(
        cfg["min_kv_hit_ratio_for_local"]
    )
if cfg.get("max_prefill_queue_tokens_for_remote") is not None:
    os.environ["DYN_CONDITIONAL_PD_MAX_PREFILL_QUEUE_FOR_REMOTE"] = str(
        cfg["max_prefill_queue_tokens_for_remote"]
    )

for key, value in sorted(os.environ.items()):
    if key.startswith("DYN_CONDITIONAL_PD"):
        print(f"export {key}={value}")
PY
