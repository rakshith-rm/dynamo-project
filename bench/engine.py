from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Protocol

from conditional_pd.config import RoutingConfig
from conditional_pd.dynamo_policy import DynamoPrefillRouterPolicy
from conditional_pd.router import ConditionalPDRouter, RouteDecision
from conditional_pd.types import RequestSignals, RoutePath


@dataclass(frozen=True)
class TraceRequest:
    uncached_tokens: int
    cached_tokens: int
    decode_output_tokens: int = 32


@dataclass
class SimulatedQueues:
    prefill_tokens: float = 0.0
    decode_tokens: float = 0.0

    def snapshot(self) -> tuple[float, float]:
        return self.prefill_tokens, self.decode_tokens


@dataclass
class BenchResult:
    policy: str
    requests: int
    local_bypass_count: int
    remote_prefill_count: int
    total_ttft_ms: float
    avg_ttft_ms: float
    total_kv_transfers: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class RequestRouteRecord:
    index: int
    uncached_tokens: int
    cached_tokens: int
    kv_hit_ratio: float
    path: str
    reason: str


class RoutingPolicy(Protocol):
    def decide(self, signals: RequestSignals) -> RouteDecision: ...


def load_trace(path: Path | None) -> list[TraceRequest]:
    if path is None:
        rng = random.Random(42)
        workload: list[TraceRequest] = []
        for _ in range(500):
            cached = rng.choice([0, 0, 128, 512, 2048])
            uncached = rng.choice([16, 32, 64, 128, 256, 512, 1024])
            workload.append(
                TraceRequest(
                    uncached_tokens=uncached,
                    cached_tokens=cached,
                    decode_output_tokens=rng.randint(16, 128),
                )
            )
        return workload

    raw = json.loads(path.read_text())
    return [TraceRequest(**row) for row in raw]


def _latency_ms(
    decision: RouteDecision,
    req: TraceRequest,
    *,
    local_prefill_per_token: float,
    remote_prefill_per_token: float,
    kv_transfer_ms: float,
    decode_queue_ms: float,
    prefill_queue_ms: float,
) -> tuple[float, float, float, float, float]:
    uncached = max(req.uncached_tokens, 1)
    if decision.path is RoutePath.LOCAL:
        prefill_ms = uncached * local_prefill_per_token
        return prefill_ms, 0.0, decode_queue_ms, 0.0, prefill_ms + decode_queue_ms

    prefill_ms = uncached * remote_prefill_per_token + prefill_queue_ms
    ttft = prefill_ms + kv_transfer_ms + decode_queue_ms
    return prefill_ms, kv_transfer_ms, decode_queue_ms, prefill_queue_ms, ttft


def run_policy(
    name: str,
    workload: list[TraceRequest],
    *,
    decide: Callable[[RequestSignals], RouteDecision],
    record_completion: Callable[..., None] | None = None,
    seed: int = 7,
    verbose: bool = False,
) -> tuple[BenchResult, list[RequestRouteRecord]]:
    rng = random.Random(seed)
    queues = SimulatedQueues()
    local_bypass = 0
    remote_prefill = 0
    total_ttft = 0.0
    kv_transfers = 0
    routes: list[RequestRouteRecord] = []

    local_prefill_per_token = 0.09
    remote_prefill_per_token = 0.05
    kv_transfer_ms = 14.0

    for index, req in enumerate(workload):
        prefill_q, decode_q = queues.snapshot()
        signals = RequestSignals(
            uncached_tokens=req.uncached_tokens,
            cached_tokens=req.cached_tokens,
            decode_queue_tokens=decode_q,
            prefill_queue_tokens=prefill_q,
        )
        decision = decide(signals)

        if verbose:
            routes.append(
                RequestRouteRecord(
                    index=index,
                    uncached_tokens=req.uncached_tokens,
                    cached_tokens=req.cached_tokens,
                    kv_hit_ratio=round(signals.kv_hit_ratio, 3),
                    path=decision.path.value,
                    reason=decision.reason,
                )
            )

        decode_queue_ms = decode_q * 0.002 + rng.uniform(0.0, 1.5)
        prefill_queue_ms = prefill_q * 0.004 + rng.uniform(0.0, 2.0)

        prefill_ms, transfer_ms, decode_wait_ms, prefill_wait_ms, ttft = _latency_ms(
            decision,
            req,
            local_prefill_per_token=local_prefill_per_token,
            remote_prefill_per_token=remote_prefill_per_token,
            kv_transfer_ms=kv_transfer_ms,
            decode_queue_ms=decode_queue_ms,
            prefill_queue_ms=prefill_queue_ms,
        )
        total_ttft += ttft

        if decision.path is RoutePath.LOCAL:
            local_bypass += 1
            queues.decode_tokens += req.uncached_tokens + req.decode_output_tokens
        else:
            remote_prefill += 1
            kv_transfers += 1
            queues.prefill_tokens += req.uncached_tokens
            queues.decode_tokens += req.decode_output_tokens

        if record_completion is not None:
            record_completion(
                decision,
                uncached_tokens=req.uncached_tokens,
                prefill_ms=prefill_ms,
                kv_transfer_ms=transfer_ms,
                decode_queue_wait_ms=decode_wait_ms,
                prefill_queue_wait_ms=prefill_wait_ms,
            )

        queues.prefill_tokens = max(0.0, queues.prefill_tokens - 32.0)
        queues.decode_tokens = max(0.0, queues.decode_tokens - 24.0)

    count = len(workload)
    result = BenchResult(
        policy=name,
        requests=count,
        local_bypass_count=local_bypass,
        remote_prefill_count=remote_prefill,
        total_ttft_ms=total_ttft,
        avg_ttft_ms=total_ttft / count if count else 0.0,
        total_kv_transfers=kv_transfers,
    )
    return result, routes


def run_dynamo_current(
    workload: list[TraceRequest],
    *,
    prefill_workers_active: bool = True,
    verbose: bool = False,
) -> tuple[BenchResult, list[RequestRouteRecord]]:
    policy = DynamoPrefillRouterPolicy(prefill_workers_active=prefill_workers_active)
    return run_policy(
        "dynamo_current",
        workload,
        decide=policy.decide,
        verbose=verbose,
    )


def run_conditional_pd(
    workload: list[TraceRequest],
    config: RoutingConfig,
    *,
    verbose: bool = False,
) -> tuple[BenchResult, list[RequestRouteRecord]]:
    router = ConditionalPDRouter.from_config(config)

    def record(decision: RouteDecision, **kwargs: float | int) -> None:
        router.record_completion(decision, **kwargs)

    return run_policy(
        "conditional_pd",
        workload,
        decide=router.decide,
        record_completion=record,
        verbose=verbose,
    )


def run_always_disagg(
    workload: list[TraceRequest],
    *,
    verbose: bool = False,
) -> tuple[BenchResult, list[RequestRouteRecord]]:
    router = ConditionalPDRouter.with_defaults()

    def decide(signals: RequestSignals) -> RouteDecision:
        return RouteDecision(
            path=RoutePath.REMOTE_PREFILL,
            costs=router.cost_model.estimate(signals, router.metrics),
            reason="always_disagg_baseline",
        )

    return run_policy("always_disagg", workload, decide=decide, verbose=verbose)
