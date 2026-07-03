# Dynamo vs conditional P/D comparison

Dynamo is cloned at [`dynamo/`](../dynamo/). Conditional P/D is implemented directly in:

| File | Change |
|------|--------|
| `dynamo/lib/llm/src/kv_router/prefill_router/conditional.rs` | Routing policy (port of `src/conditional_pd/`) |
| `dynamo/lib/llm/src/kv_router/prefill_router/mod.rs` | Bypass hook before `select_and_dispatch_prefill` |
| `dynamo/lib/runtime/src/config/environment_names.rs` | `DYN_CONDITIONAL_PD_*` env vars |
| `dynamo/components/src/dynamo/frontend/frontend_args.py` | `--conditional-pd` CLI flag |
| `dynamo/components/src/dynamo/frontend/main.py` | Publishes env to Rust |

## Two modes

| Mode | Dynamo behavior | Enable |
|------|-----------------|--------|
| **dynamo_current** | Always remote prefill when prefill workers are active | Default (no flag) |
| **conditional_pd** | Per-request bypass to local decode when cheaper | `--conditional-pd` or `DYN_CONDITIONAL_PD=1` |

## Run disagg on same GPU

```bash
cd dynamo

# Baseline: always disagg P/D
bash examples/backends/vllm/launch/disagg_same_gpu.sh

# Conditional P/D (same script + flag)
DYN_CONDITIONAL_PD=1 bash examples/backends/vllm/launch/disagg_same_gpu.sh

# Or with frontend flag (if launching frontend separately):
python -m dynamo.frontend --conditional-pd
```

## Tune thresholds

Match `bench/configs/default.json` to Dynamo env vars:

```bash
source <(bash ../scripts/export_conditional_pd_env.sh ../bench/configs/default.json)
```

| JSON field | Env var |
|------------|---------|
| `min_uncached_for_remote` | `DYN_CONDITIONAL_PD_MIN_UNCACHED_FOR_REMOTE` |
| `force_remote_above_uncached` | `DYN_CONDITIONAL_PD_FORCE_REMOTE_ABOVE_UNCACHED` |
| `min_kv_hit_ratio_for_local` | `DYN_CONDITIONAL_PD_MIN_KV_HIT_RATIO_FOR_LOCAL` |
| `max_prefill_queue_tokens_for_remote` | `DYN_CONDITIONAL_PD_MAX_PREFILL_QUEUE_FOR_REMOTE` |

## Offline Python comparison (no GPU)

From repo root:

```bash
python -m bench.compare --trace bench/traces/mixed_workload.json --verbose
```

Runs only **dynamo_current** vs **conditional_pd** on the same simulated trace.

## Rust tests

```bash
cd dynamo
cargo test -p dynamo-llm conditional_pd -- --nocapture
```
