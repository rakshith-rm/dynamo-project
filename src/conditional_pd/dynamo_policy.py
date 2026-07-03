from __future__ import annotations

from dataclasses import dataclass

from conditional_pd.cost_model import AdaptiveCostModel, CostBreakdown
from conditional_pd.metrics import RuntimeMetrics
from conditional_pd.router import RouteDecision
from conditional_pd.types import RequestSignals, RoutePath

# Source of truth in Dynamo upstream:
# lib/llm/src/kv_router/prefill_router/mod.rs (PrefillRouter::generate)
DYNAMO_PREFILL_ROUTER_PATH = (
    "lib/llm/src/kv_router/prefill_router/mod.rs"
)


@dataclass
class DynamoPrefillRouterPolicy:
    """
    Python mirror of Dynamo's current PrefillRouter routing behavior.

    Today on main:
    - prefill workers inactive → skip remote prefill, route directly to decode
      (single-GPU / colocated inference path).
    - prefill workers active   → every request goes through select_and_dispatch_prefill
      (always disaggregated remote prefill).
    """

    prefill_workers_active: bool = True
    metrics: RuntimeMetrics | None = None
    cost_model: AdaptiveCostModel | None = None

    def decide(self, request: RequestSignals) -> RouteDecision:
        costs = self._estimate(request)

        if not self.prefill_workers_active:
            return RouteDecision(
                path=RoutePath.LOCAL,
                costs=costs,
                reason="dynamo_lifecycle_not_active_decode_only",
            )

        return RouteDecision(
            path=RoutePath.REMOTE_PREFILL,
            costs=costs,
            reason="dynamo_always_remote_prefill_when_active",
        )

    def _estimate(self, request: RequestSignals) -> CostBreakdown:
        metrics = self.metrics or RuntimeMetrics()
        cost_model = self.cost_model or AdaptiveCostModel()
        return cost_model.estimate(request, metrics)
