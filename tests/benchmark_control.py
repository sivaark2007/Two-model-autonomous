"""Run with python3 tests/benchmark_control.py. Offline only, fake ROS and boards.

Wall times include synchronous simulated subscribers. Simulated timer periods
are reference budgets, not measurements of ROS scheduling or hardware latency.
"""
import json
import time

import numpy as np

from test_behaviour_ros import Stack


def timed(callback, samples):
    def measure():
        start = time.perf_counter_ns()
        result = callback()
        samples.append((time.perf_counter_ns() - start) / 1e6)
        return result
    return measure


def benchmark(warmup=5, seconds=30):
    stack = Stack().go().run(seconds=warmup)
    start_s = stack.s
    measurements = {}
    for timer in stack.timers:
        period, callback, _ = timer
        samples = []
        measurements[callback.__qualname__] = (period * 1000, samples)
        timer[1] = timed(callback, samples)
    stack.run(seconds=seconds)
    report = {}
    for name, (budget, samples) in measurements.items():
        report[name] = {
            "calls": len(samples),
            "period_ms": round(budget, 3),
            "over_period": sum(value > budget for value in samples),
            **{f"p{p}_ms": round(float(np.percentile(samples, p)), 4)
               for p in (50, 95, 99)},
        }
    return {"simulated_seconds": seconds, "warmup_seconds": warmup,
            "distance_m": round(float(stack.s - start_s), 2),
            "callbacks": report}


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
