from __future__ import annotations

from conditional_pd.config import RoutingConfig
from conditional_pd.dynamo_policy import DynamoPrefillRouterPolicy
from conditional_pd.router import ConditionalPDRouter
from conditional_pd.types import RequestSignals, RoutePath


def _signals(**kwargs: float | int) -> RequestSignals:
    defaults = {
        "uncached_tokens": 100,
        "cached_tokens": 0,
        "decode_queue_tokens": 0.0,
        "prefill_queue_tokens": 0.0,
    }
    defaults.update(kwargs)
    return RequestSignals(**defaults)  # type: ignore[arg-type]


def test_dynamo_always_remote_when_prefill_active() -> None:
    policy = DynamoPrefillRouterPolicy(prefill_workers_active=True)
    for uncached in (16, 64, 512, 2048):
        decision = policy.decide(_signals(uncached_tokens=uncached))
        assert decision.path is RoutePath.REMOTE_PREFILL
        assert decision.reason == "dynamo_always_remote_prefill_when_active"


def test_dynamo_decode_only_when_no_prefill_workers() -> None:
    policy = DynamoPrefillRouterPolicy(prefill_workers_active=False)
    decision = policy.decide(_signals(uncached_tokens=1024))
    assert decision.path is RoutePath.LOCAL
    assert decision.reason == "dynamo_lifecycle_not_active_decode_only"


def test_conditional_short_prompt_stays_local() -> None:
    router = ConditionalPDRouter.from_config(RoutingConfig(min_uncached_for_remote=64))
    decision = router.decide(_signals(uncached_tokens=32, cached_tokens=512))
    assert decision.path is RoutePath.LOCAL
    assert "min_remote" in decision.reason


def test_conditional_high_kv_hit_stays_local() -> None:
    router = ConditionalPDRouter.from_config(
        RoutingConfig(min_uncached_for_remote=0, min_kv_hit_ratio_for_local=0.75)
    )
    decision = router.decide(_signals(uncached_tokens=200, cached_tokens=900))
    assert decision.path is RoutePath.LOCAL
    assert decision.reason == "kv_hit_ratio_above_local_threshold"


def test_conditional_force_remote_for_long_prompts() -> None:
    router = ConditionalPDRouter.from_config(
        RoutingConfig(
            min_uncached_for_remote=0,
            force_remote_above_uncached=512,
            min_kv_hit_ratio_for_local=None,
        )
    )
    decision = router.decide(_signals(uncached_tokens=1024))
    assert decision.path is RoutePath.REMOTE_PREFILL
    assert decision.reason == "uncached_tokens_above_force_remote_threshold"
