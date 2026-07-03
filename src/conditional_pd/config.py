from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from conditional_pd.cost_model import CostWeights


@dataclass
class RoutingConfig:
    """
    Tunable conditions for choosing disaggregated P/D vs single-GPU (local) inference.

    LOCAL  = colocated prefill+decode on the decode worker (no remote prefill / KV xfer).
    REMOTE = disaggregated path through the prefill worker pool.
    """

    # --- token size gates ---
    # Uncached tokens at or below this always stay local (short prompts).
    min_uncached_for_remote: int = 64
    # Uncached tokens at or above this always go remote when set (long prompts).
    force_remote_above_uncached: int | None = 512

    # --- KV cache gate ---
    # When kv_hit_ratio >= this, prefer local even for longer prompts.
    min_kv_hit_ratio_for_local: float | None = 0.75

    # --- queue pressure gate ---
    # When prefill queue depth exceeds this, prefer local (prefill pool is busy).
    max_prefill_queue_tokens_for_remote: float | None = 256.0

    # --- cost model weights ---
    cost_weights: CostWeights = field(default_factory=CostWeights)

    # --- deployment context (mirrors Dynamo PrefillRouter lifecycle) ---
    # False = no prefill workers discovered → Dynamo routes decode-only (single GPU).
    prefill_workers_active: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RoutingConfig:
        weights_data = data.pop("cost_weights", {})
        weights = CostWeights(**weights_data) if weights_data else CostWeights()
        return cls(cost_weights=weights, **data)

    @classmethod
    def from_json(cls, path: Path) -> RoutingConfig:
        return cls.from_dict(json.loads(path.read_text()))

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["cost_weights"] = asdict(self.cost_weights)
        return payload

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2))
