"""MLflow tracking and system sampling, without hardware or a remote server."""

import json
import time
from pathlib import Path

import pytest

from macreduce.federation.plan import load_plan
from macreduce.federation.tracking import SystemSampler, Tracker, mactop_row

SAMPLE = {
    "timestamp": "2026-11-29T16:15:59-05:00",
    "soc_metrics": {"total_power": 14.2, "gpu_power": 6.5, "cpu_power": 2.6, "ane_power": 0,
                    "dram_power": 0.7, "gpu_active": 88.0, "gpu_freq_mhz": 1400,
                    "soc_temp": 70.1, "gpu_temp": 66.0, "dram_bw_combined_gbs": 15.0},
    "memory": {"used": 9_000_000_000, "swap_used": 0},
    "net_disk": {"in_bytes_per_sec": 1_000_000, "out_bytes_per_sec": 250_000},
    "network_links": {"wifi": {"tx_rate_mbps": 300}},
    "battery": {"percent": 80, "on_ac_power": True},
    "cpu_usage": 40.0, "thermal_state": "Fair",
}


def test_mactop_lines_parse_and_missing_fields_stay_absent():
    first = mactop_row("[" + json.dumps(SAMPLE))
    later = mactop_row("," + json.dumps({"timestamp": SAMPLE["timestamp"], "soc_metrics": {}}))
    assert mactop_row("]") is None
    assert first["sys/power_gpu_w"] == 6.5
    assert first["sys/net_in_mbps"] == pytest.approx(8.0)
    assert first["sys/thermal_level"] == 1
    assert first["sys/on_ac_power"] == 1
    assert later["sys/power_total_w"] is None
    assert later["sys/on_ac_power"] is None


def test_sampler_that_never_got_a_sample_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/true")
    summary = SystemSampler(tmp_path, machine=tmp_path.name).start().stop()
    assert summary["status"].startswith("no samples")
    assert summary["energy_total_j"] is None


def test_second_sampler_on_the_same_machine_does_not_start_mactop(tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/true")
    first = SystemSampler(tmp_path / "a", machine=tmp_path.name).start()
    second = SystemSampler(tmp_path / "b", machine=tmp_path.name).start()
    assert second.status.startswith("shared")
    first.stop()
    second.stop()


def test_sampler_window_means_skip_missing_fields():
    sampler = SystemSampler.__new__(SystemSampler)
    sampler._lock = __import__("threading").Lock()
    sampler._recent = __import__("collections").deque(maxlen=15)
    sampler._recent.append({"sys/gpu_active_pct": 80.0, "sys/power_ane_w": 2.0,
                            "sys/power_gpu_w": None})
    sampler._recent.append({"sys/gpu_active_pct": 100.0, "sys/power_ane_w": 4.0,
                            "sys/power_gpu_w": 6.0})
    window = sampler.window()
    assert window["sys_gpu_active_pct"] == 90.0
    assert window["sys_power_ane_w"] == 3.0
    assert window["sys_power_gpu_w"] == 6.0


def test_tailscale_metrics_are_deltas_between_snapshots():
    pytest.importorskip("flwr")
    from macreduce.federation.flower import _tailscale_metrics

    def snap(rx, tx, path="direct"):
        return {"available": True, "peers": [{"path": path, "rx_bytes": rx, "tx_bytes": tx},
                                             {"path": "derp", "rx_bytes": rx, "tx_bytes": tx}]}

    first, totals = _tailscale_metrics(snap(1_000_000, 2_000_000), None)
    assert first == {"net/peers_direct": 1, "net/peers_relayed": 1}
    second, _ = _tailscale_metrics(snap(4_000_000, 2_500_000), totals)
    assert second["net/tailscale_rx_mb"] == pytest.approx(6.0)
    assert second["net/tailscale_tx_mb"] == pytest.approx(1.0)


def test_unreachable_tracking_server_is_an_error(monkeypatch):
    pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "2")
    with pytest.raises(RuntimeError, match="unreachable"):
        Tracker("http://127.0.0.1:9", "run", "coordinator", load_plan(Path("configs/federation.yaml")))


def test_tracker_logs_resumes_and_nests_worker_runs(tmp_path):
    pytest.importorskip("sqlalchemy")
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    plan = load_plan(Path("configs/federation.yaml"))
    coordinator = Tracker(uri, "run-1", "coordinator", plan)
    coordinator.metrics({"round/barrier_s": 40.0, "absent": None}, step=1)
    coordinator.close()
    worker = Tracker(uri, "run-1", "worker", plan, client="m1-air-gpu")
    worker.series([("train/loss", 3.5, 1, time.time()), ("train/loss", 3.4, 2, time.time())])
    worker.close()
    again = Tracker(uri, "run-1", "worker", plan, client="m1-air-gpu")
    again.close()
    client = mlflow.tracking.MlflowClient(uri)
    assert again.run_id == worker.run_id
    run = client.get_run(worker.run_id)
    assert run.data.tags["mlflow.parentRunId"] == coordinator.run_id
    assert run.data.params["local_steps"] == "32"
    assert [m.value for m in client.get_metric_history(worker.run_id, "train/loss")] == [3.5, 3.4]
    assert client.get_run(coordinator.run_id).data.metrics == {"round/barrier_s": 40.0}
    assert worker.failures == 0
