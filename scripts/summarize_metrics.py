"""Summarize successful EOU-to-first-audio measurements from a JSONL file."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable
from numbers import Real
from pathlib import Path

import numpy as np


def successful_eou_latencies(records: Iterable[dict[str, object]]) -> list[float]:
    """Return usable EOU-to-first-audio latencies from successful turn records."""
    values: list[float] = []
    for record in records:
        latency_ms = record.get("eou_to_first_audio_ms")
        if (
            record.get("error") is None
            and isinstance(latency_ms, Real)
            and not isinstance(latency_ms, bool)
            and math.isfinite(latency_ms)
            and latency_ms >= 0
        ):
            values.append(float(latency_ms))
    return values


def read_records(path: Path) -> list[dict[str, object]]:
    """Read non-empty JSON Lines records from *path*."""
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize successful EOU-to-first-audio metrics from JSONL."
    )
    parser.add_argument("path", type=Path, help="Path to a UTF-8 metrics JSONL file")
    args = parser.parse_args()

    values = successful_eou_latencies(read_records(args.path))
    if not values:
        raise SystemExit("No successful records with eou_to_first_audio_ms were found.")

    percentiles = np.percentile(values, [50, 95])
    print(f"samples={len(values)}")
    print(f"p50_ms={percentiles[0]:.3f}")
    print(f"p95_ms={percentiles[1]:.3f}")
    print(f"max_ms={max(values):.3f}")


if __name__ == "__main__":
    main()
