# dynamo-project

Adaptive **conditional prefill/decode routing** for [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo).

Standard disaggregated serving sends every request through remote prefill, even when local colocated prefill+decode would be cheaper (short prompts, high KV cache hit, busy prefill pool). Dynamo tracks this as roadmap item **Conditional Prefill/Decode Disaggregation** ([#9178](https://github.com/ai-dynamo/dynamo/issues/9178)) — documented but not implemented in `PrefillRouter` on main.

This repo is a self-contained prototype you can benchmark locally, then port into Dynamo upstream.

## What it does

Per request, compare estimated cost:

```
local_cost  = f(uncached_tokens, decode_queue, kv_hit_ratio)
remote_cost = f(uncached_tokens, prefill_queue, kv_transfer, decode_queue)
```

Choose **local bypass** or **remote prefill** using rolling runtime averages that adapt to the current workload.

## Layout

```
dynamo/                 Cloned Dynamo repo with conditional P/D patch
src/conditional_pd/     Python reference policy (kept in sync with dynamo/conditional.rs)
bench/compare.py        2-way compare: dynamo_current vs conditional_pd
integration/            Hook notes + comparison guide
```

## Quick start

```powershell
cd c:\Rakshith\Projects\dynamo-project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

pytest
python -m bench.compare --trace bench/traces/mixed_workload.json --verbose
```

## Run stock Dynamo on RTX 4060 (baseline, no conditional PD)

Your error is **`No module named 'dynamo'`** — the Dynamo package is not installed in your venv yet (only `conditional-pd` is).

### 1. Install Dynamo + vLLM backend (WSL)

```bash
source /home/raksh/projects/venv/bin/activate
sudo apt install -y python3-dev libxcb1   # if not already installed
pip install --pre "ai-dynamo[vllm]"
```

This installs the **official PyPI release** (vanilla Dynamo, not your conditional PD patch). Install takes several minutes (pulls vLLM, torch, etc.).

Verify:

```bash
python3 -m dynamo.frontend --help
python3 -m dynamo.vllm --help
```

### 2. Run disagg on same GPU

The launch script defaults to **etcd** discovery, which fails on a laptop without etcd. Use **file** discovery:

```bash
cd /mnt/c/Rakshith/Projects/dynamo-project
bash scripts/run_dynamo_baseline.sh
```

Or manually:

```bash
export DYN_DISCOVERY_BACKEND=file
cd dynamo
bash examples/backends/vllm/launch/disagg_same_gpu.sh
```

### 3. Test

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 32
  }'
```

### RTX 4060 Laptop (8 GiB)

Dynamo's tests profile `disagg_same_gpu.sh` at **~7.3 GiB** for Qwen3-0.6B — it should fit, but it's tight. Close other GPU apps. If you OOM, the wrapper script lowers defaults (`MAX_MODEL_LEN=2048`, smaller KV cache). Override further:

```bash
MAX_MODEL_LEN=1024 DEFAULT_KV_CACHE_BYTES=384000000 bash scripts/run_dynamo_baseline.sh
```

### When you want your conditional PD patch

That requires **building Dynamo from source** in `dynamo/` (Rust + maturin), not PyPI. Your patch is off by default until `DYN_CONDITIONAL_PD=1` or `--conditional-pd`.

See [integration/DYNAMO_COMPARISON.md](integration/DYNAMO_COMPARISON.md).

Example output:

```json
{
  "delta": {
    "avg_ttft_ms": -3.2,
    "kv_transfers_saved": 4,
    "local_bypass_rate": 0.5
  }
}
```

## Next steps toward upstream

1. Port `ConditionalPDRouter::decide()` into `lib/llm/src/kv_router/prefill_router/mod.rs`
2. Benchmark with Dynamo mocker offline disagg replay (`docs/dynosim/runs.md`)
3. E2E test on `disagg_same_gpu.sh` (vLLM, single GPU)

See [integration/PREFILL_ROUTER.md](integration/PREFILL_ROUTER.md) for exact hook points.

## Workspace note

This project lives at `c:\Rakshith\Projects\dynamo-project`. If your IDE still shows `kernel-project`, close that folder and open `dynamo-project` instead (the old folder only retained `.git` because Cursor had it locked during rename).
