from __future__ import annotations

from dataclasses import dataclass

from conditional_pd.config import RoutingConfig
from conditional_pd.cost_model import AdaptiveCostModel, CostBreakdown, CostWeights
from conditional_pd.metrics import RuntimeMetrics
from conditional_pd.types import RequestSignals, RoutePath


@dataclass(frozen=True)
class RouteDecision:
    path: RoutePath
    costs: CostBreakdown
    reason: str


@dataclass
class ConditionalPDRouter:
    """
    Policy-driven conditional P/D router.

    Mirrors the decision point that belongs in Dynamo's PrefillRouter:
    skip remote prefill when local colocated prefill+decode is cheaper.
    """

    metrics: RuntimeMetrics
    cost_model: AdaptiveCostModel
    config: RoutingConfig

    @classmethod
    def with_defaults(cls) -> ConditionalPDRouter:
        return cls.from_config(RoutingConfig())

    @classmethod
    def from_config(cls, config: RoutingConfig) -> ConditionalPDRouter:
        return cls(
            metrics=RuntimeMetrics(),
            cost_model=AdaptiveCostModel(config.cost_weights),
            config=config,
        )

    def decide(self, request: RequestSignals) -> RouteDecision:
        costs = self.cost_model.estimate(request, self.metrics)

        if not self.config.prefill_workers_active:
            return RouteDecision(
                path=RoutePath.LOCAL,
                costs=costs,
                reason="prefill_workers_inactive_single_gpu",
            )

        if request.uncached_tokens <= self.config.min_uncached_for_remote:
            return RouteDecision(
                path=RoutePath.LOCAL,
                costs=costs,
                reason="uncached_tokens_below_min_remote_threshold",
            )

        if (
            self.config.force_remote_above_uncached is not None
            and request.uncached_tokens >= self.config.force_remote_above_uncached
        ):
            return RouteDecision(
                path=RoutePath.REMOTE_PREFILL,
                costs=costs,
                reason="uncached_tokens_above_force_remote_threshold",
            )

        if (
            self.config.min_kv_hit_ratio_for_local is not None
            and request.kv_hit_ratio >= self.config.min_kv_hit_ratio_for_local
        ):
            return RouteDecision(
                path=RoutePath.LOCAL,
                costs=costs,
                reason="kv_hit_ratio_above_local_threshold",
            )

        if (
            self.config.max_prefill_queue_tokens_for_remote is not None
            and request.prefill_queue_tokens
            > self.config.max_prefill_queue_tokens_for_remote
        ):
            return RouteDecision(
                path=RoutePath.LOCAL,
                costs=costs,
                reason="prefill_queue_above_remote_threshold",
            )

        if costs.chosen_is_local:
            return RouteDecision(
                path=RoutePath.LOCAL,
                costs=costs,
                reason="local_cost_le_remote_cost",
            )

        return RouteDecision(
            path=RoutePath.REMOTE_PREFILL,
            costs=costs,
            reason="remote_cost_lt_local_cost",
        )

    def record_completion(
        self,
        decision: RouteDecision,
        *,
        uncached_tokens: int,
        prefill_ms: float,
        kv_transfer_ms: float = 0.0,
        decode_queue_wait_ms: float = 0.0,
        prefill_queue_wait_ms: float = 0.0,
    ) -> None:
        self.metrics.record_completion(
            decision.path,
            uncached_tokens=uncached_tokens,
            prefill_ms=prefill_ms,
            kv_transfer_ms=kv_transfer_ms,
            decode_queue_wait_ms=decode_queue_wait_ms,
            prefill_queue_wait_ms=prefill_queue_wait_ms,
        )

    def with_weights(self, weights: CostWeights) -> ConditionalPDRouter:
        return ConditionalPDRouter(
            metrics=self.metrics,
            cost_model=AdaptiveCostModel(weights),
            config=RoutingConfig(
                min_uncached_for_remote=self.config.min_uncached_for_remote,
                force_remote_above_uncached=self.config.force_remote_above_uncached,
                min_kv_hit_ratio_for_local=self.config.min_kv_hit_ratio_for_local,
                max_prefill_queue_tokens_for_remote=self.config.max_prefill_queue_tokens_for_remote,
                cost_weights=weights,
                prefill_workers_active=self.config.prefill_workers_active,
            ),
        )
