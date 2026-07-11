"""Small benchmark harness shared by TT-XLA examples."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class BenchmarkResult:
    """Warm-cache latency and throughput summary."""

    batch_size: int
    iterations: int
    total_seconds: float
    latency_ms_per_iteration: float
    examples_per_second: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


def benchmark_callable(
    fn: Callable[..., Any],
    *args: Any,
    batch_size: int,
    warmup: int = 3,
    iterations: int = 20,
    synchronize: Callable[[], None] | None = None,
) -> BenchmarkResult:
    """Benchmark a callable after warmup, synchronizing around the timed region."""

    if batch_size < 1 or warmup < 0 or iterations < 1:
        raise ValueError("batch_size and iterations must be positive; warmup cannot be negative")

    for _ in range(warmup):
        fn(*args)
    if synchronize is not None:
        synchronize()

    started = time.perf_counter()
    for _ in range(iterations):
        fn(*args)
    if synchronize is not None:
        synchronize()
    elapsed = time.perf_counter() - started

    return BenchmarkResult(
        batch_size=batch_size,
        iterations=iterations,
        total_seconds=elapsed,
        latency_ms_per_iteration=(elapsed / iterations) * 1000.0,
        examples_per_second=(batch_size * iterations) / elapsed,
    )
