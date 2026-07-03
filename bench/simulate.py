from __future__ import annotations

import argparse
import json
from pathlib import Path

from bench.engine import load_trace, run_conditional_pd, run_dynamo_current
from conditional_pd.config import RoutingConfig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Dynamo current vs conditional P/D routing."
    )
    parser.add_argument("--trace", type=Path, help="Optional JSON trace file")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("bench/configs/default.json"),
        help="Routing thresholds for conditional_pd",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("bench/results/latest.json"),
        help="Where to write benchmark summary JSON",
    )
    args = parser.parse_args()

    workload = load_trace(args.trace)
    config = RoutingConfig.from_json(args.config)
    config.prefill_workers_active = True

    dynamo, _ = run_dynamo_current(workload, prefill_workers_active=True)
    conditional, _ = run_conditional_pd(workload, config)

    summary = {
        "workload_size": len(workload),
        "config": config.to_dict(),
        "dynamo_current": dynamo.to_dict(),
        "conditional_pd": conditional.to_dict(),
        "delta": {
            "avg_ttft_ms": conditional.avg_ttft_ms - dynamo.avg_ttft_ms,
            "kv_transfers_saved": dynamo.total_kv_transfers - conditional.total_kv_transfers,
            "local_bypass_rate": conditional.local_bypass_count / len(workload),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
