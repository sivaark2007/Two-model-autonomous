from benchmark_control import benchmark


def test_control_benchmark_excludes_warmup():
    report = benchmark(warmup=1, seconds=1)
    counts = {"BehaviourNode.tick": 20, "SafetyGate.tick": 20,
              "VehicleBridge.tick": 20, "VehicleBridge.poll": 100}
    assert report["callbacks"].keys() == counts.keys()
    for name, row in report["callbacks"].items():
        assert row["calls"] == counts[name]
        assert 0 <= row["p50_ms"] <= row["p95_ms"] <= row["p99_ms"]
        assert 0 <= row["over_period"] <= row["calls"]
