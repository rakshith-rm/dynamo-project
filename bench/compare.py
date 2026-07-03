from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from bench.engine import load_trace, run_conditional_pd, run_dynamo_current
from conditional_pd.config import RoutingConfig


def _delta_vs(base: dict, candidate: dict) -> dict:
    return {
        "avg_ttft_ms": candidate["avg_ttft_ms"] - base["avg_ttft_ms"],
        "kv_transfers_saved": base["total_kv_transfers"] - candidate["total_kv_transfers"],
        "local_bypass_rate": candidate["local_bypass_count"] / candidate["requests"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare Dynamo current (always disagg P/D) vs conditional P/D routing."
        )
    )
    parser.add_argument(
        "--trace",
        type=Path,
        help="JSON trace: [{uncached_tokens, cached_tokens, decode_output_tokens}]",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("bench/configs/default.json"),
        help="Routing thresholds for conditional_pd (mirrors dynamo/ env vars)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Include per-request route decisions",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("bench/results/compare.json"),
        help="Where to write comparison JSON",
    )
    args = parser.parse_args()

    workload = load_trace(args.trace)
    config = RoutingConfig.from_json(args.config)
    config.prefill_workers_active = True

    dynamo_result, dynamo_routes = run_dynamo_current(
        workload,
        prefill_workers_active=True,
        verbose=args.verbose,
    )
    conditional_config = RoutingConfig.from_dict(
        {**config.to_dict(), "prefill_workers_active": True}
    )
    conditional_result, conditional_routes = run_conditional_pd(
        workload, conditional_config, verbose=args.verbose
    )

    summary = {
        "workload_size": len(workload),
        "config": conditional_config.to_dict(),
        "dynamo_repo": "dynamo/lib/llm/src/kv_router/prefill_router/",
        "policies": {
            "dynamo_current": dynamo_result.to_dict(),
            "conditional_pd": conditional_result.to_dict(),
        },
        "delta": _delta_vs(dynamo_result.to_dict(), conditional_result.to_dict()),
    }

    if args.verbose:
        summary["routes"] = {
            "dynamo_current": [asdict(r) for r in dynamo_routes],
            "conditional_pd": [asdict(r) for r in conditional_routes],
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
