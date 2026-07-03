# Dynamo integration: conditional P/D hook

This project prototypes the routing policy that belongs upstream in
[ai-dynamo/dynamo](https://github.com/ai-dynamo/dynamo). Conditional prefill/decode
is on the 1.3 roadmap but is **not implemented** in `PrefillRouter` today.

## Current behavior (main branch)

`lib/llm/src/kv_router/prefill_router/mod.rs`:

- When prefill workers are active, **every** request goes through remote prefill.
- Fallback to decode-only happens only when no prefill workers exist.

## Implemented in this workspace

Conditional P/D is patched directly in the cloned `dynamo/` repo. See
[integration/DYNAMO_COMPARISON.md](../integration/DYNAMO_COMPARISON.md).

## Target behavior

Before `select_and_dispatch_prefill`, evaluate request signals and either:

1. **Bypass** — skip remote prefill, route directly to decode (local chunked prefill), or
2. **Disaggregate** — existing prefill → KV transfer → decode path.

## Suggested Rust integration sketch

```rust
// In PrefillRouter::generate, after lifecycle_state() == Active check:

let signals = RequestSignals {
    uncached_tokens: req.uncached_token_count(),
    cached_tokens: req.cached_token_count(),
    decode_queue_tokens: self.decode_queue_depth().await?,
    prefill_queue_tokens: self.prefill_queue_depth().await?,
};

if self.conditional_router.should_bypass(&signals).await? {
    // Skip select_and_dispatch_prefill; go straight to decode router.
    return next.generate(context.map(|_| req)).await;
}

// existing remote prefill path ...
```

## Signals already available in Dynamo

| Signal | Source |
|--------|--------|
| Uncached / cached tokens | PreprocessedRequest, KV router overlap |
| Prefill queue depth | `lib/kv-router/src/scheduling/queue.rs`, `prefill_busy_threshold` |
| Decode queue depth | Router worker load, slot tracker |
| KV transfer estimate | `dynamo_frontend_kv_transfer_latency` metrics |

## Porting this Python prototype

| Python module | Rust target |
|---------------|-------------|
| `conditional_pd/metrics.py` | New `ConditionalPdMetrics` in `prefill_router/` |
| `conditional_pd/cost_model.py` | `estimate_local_vs_remote_cost()` |
| `conditional_pd/router.py` | `should_bypass()` called from `PrefillRouter::generate` |

## Benchmark path in Dynamo proper

After Rust hook lands:

1. Offline: `lib/mocker/src/replay/offline/disagg.rs` (collector already tracks bypass via `prefill_worker_idx=None`)
2. E2E: `tests/router/test_router_e2e_with_mockers.py`
3. Single GPU: `examples/backends/vllm/launch/disagg_same_gpu.sh`

## Upstream contribution checklist

- [ ] Add `--conditional-pd` frontend flag (default off)
- [ ] Implement bypass branch in `PrefillRouter`
- [ ] Emit metric: `dynamo_frontend_conditional_pd_bypass_total`
- [ ] E2E test: short prompt + high KV hit → no prefill worker assignment
- [ ] Document in `docs/components/router/router-disaggregated-serving.md`
