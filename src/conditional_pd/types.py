from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class RoutePath(str, Enum):
    """Where prefill executes for a disaggregated request."""

    LOCAL = "local"
    REMOTE_PREFILL = "remote_prefill"


@dataclass(frozen=True)
class RequestSignals:
    """Per-request inputs available at routing time."""

    uncached_tokens: int
    cached_tokens: int
    decode_queue_tokens: float
    prefill_queue_tokens: float

    @property
    def total_tokens(self) -> int:
        return self.uncached_tokens + self.cached_tokens

    @property
    def kv_hit_ratio(self) -> float:
        if self.total_tokens == 0:
            return 0.0
        return self.cached_tokens / self.total_tokens
