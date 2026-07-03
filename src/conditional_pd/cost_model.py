from __future__ import annotations

from dataclasses import dataclass

from conditional_pd.metrics import RuntimeMetrics
from conditional_pd.types import RequestSignals


@dataclass(frozen=True)
class CostWeights:
    """Relative importance of each routing signal."""

    uncached_tokens: float = 1.0
    kv_hit_bonus: float = 0.6
    decode_queue: float = 0.35
    prefill_queue: float = 0.45
    kv_transfer: float = 1.0


@dataclass(frozen=True)
class CostBreakdown:
    local_cost: float
    remote_cost: float

    @property
    def chosen_is_local(self) -> bool:
        return self.local_cost <= self.remote_cost


class AdaptiveCostModel:
    """Estimate local vs remote prefill cost using rolling runtime measurements."""

    def __init__(self, weights: CostWeights | None = None) -> None:
        self.weights = weights or CostWeights()

    def estimate(
        self, request: RequestSignals, metrics: RuntimeMetrics
    ) -> CostBreakdown:
        uncached = max(request.uncached_tokens, 0)
        decode_wait = (
            request.decode_queue_tokens
            * metrics.decode_queue_wait_ms_per_token.value
        )
        prefill_wait = (
            request.prefill_queue_tokens
            * metrics.prefill_queue_wait_ms_per_token.value
        )

        local_prefill = uncached * metrics.local_prefill_ms_per_token.value
        remote_prefill = uncached * metrics.remote_prefill_ms_per_token.value
        cache_discount = request.kv_hit_ratio * self.weights.kv_hit_bonus * remote_prefill

        local_cost = (
            self.weights.uncached_tokens * local_prefill
            + self.weights.decode_queue * decode_wait
            - cache_discount
        )
        remote_cost = (
            self.weights.uncached_tokens * remote_prefill
            + self.weights.prefill_queue * prefill_wait
            + self.weights.kv_transfer * metrics.kv_transfer_ms.value
            + self.weights.decode_queue * decode_wait
            - cache_discount
        )
        return CostBreakdown(local_cost=local_cost, remote_cost=remote_cost)
