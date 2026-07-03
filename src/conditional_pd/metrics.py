from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from conditional_pd.types import RoutePath


@dataclass
class RollingStats:
    """Exponential moving average with optional sample window."""

    alpha: float = 0.2
    value: float = 0.0
    initialized: bool = False
    samples: deque[float] = field(default_factory=lambda: deque(maxlen=256))

    def observe(self, sample: float) -> None:
        self.samples.append(sample)
        if not self.initialized:
            self.value = sample
            self.initialized = True
        else:
            self.value = (1.0 - self.alpha) * self.value + self.alpha * sample

    @property
    def mean(self) -> float:
        if not self.samples:
            return self.value
        return sum(self.samples) / len(self.samples)


@dataclass
class RuntimeMetrics:
    """Workload-adaptive runtime estimates fed into the cost model."""

    local_prefill_ms_per_token: RollingStats = field(
        default_factory=lambda: RollingStats(value=0.08)
    )
    remote_prefill_ms_per_token: RollingStats = field(
        default_factory=lambda: RollingStats(value=0.05)
    )
    kv_transfer_ms: RollingStats = field(default_factory=lambda: RollingStats(value=12.0))
    decode_queue_wait_ms_per_token: RollingStats = field(
        default_factory=lambda: RollingStats(value=0.002)
    )
    prefill_queue_wait_ms_per_token: RollingStats = field(
        default_factory=lambda: RollingStats(value=0.004)
    )

    def record_completion(
        self,
        path: RoutePath,
        *,
        uncached_tokens: int,
        prefill_ms: float,
        kv_transfer_ms: float,
        decode_queue_wait_ms: float,
        prefill_queue_wait_ms: float,
    ) -> None:
        tokens = max(uncached_tokens, 1)
        if path is RoutePath.LOCAL:
            self.local_prefill_ms_per_token.observe(prefill_ms / tokens)
        else:
            self.remote_prefill_ms_per_token.observe(prefill_ms / tokens)
            self.kv_transfer_ms.observe(kv_transfer_ms)
            self.prefill_queue_wait_ms_per_token.observe(
                prefill_queue_wait_ms / tokens
            )
        self.decode_queue_wait_ms_per_token.observe(decode_queue_wait_ms / tokens)
