"""
MLflow view of a federated run, plus per-machine system sampling.

Local JSONL files stay the record; MLflow is the shared live view. Sends happen on a
background thread, so training never waits on the tracking server. A server that is
unreachable at start is an error; failed sends later are counted and printed, never hidden.
Power, temperature and GPU activity come from mactop and are system-wide. Without mactop
those series are absent, not zero.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

EXPERIMENT = "macreduce-federation"
THERMAL = {"Nominal": 0, "Fair": 1, "Serious": 2, "Critical": 3}
SAMPLE_MS = 2000
FLUSH_S = 10.0


def _quiet_client():
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "15")
    try:
        from mlflow.tracking import MlflowClient
    except ModuleNotFoundError as exc:
        msg = "MLflow tracking needs the tracking extra: uv sync --extra tracking"
        raise RuntimeError(msg) from exc
    return MlflowClient


def flatten(prefix: str, value, out: dict) -> dict:
    if isinstance(value, dict):
        for key, item in value.items():
            flatten(f"{prefix}.{key}" if prefix else str(key), item, out)
    elif isinstance(value, list) and value and all(isinstance(row, dict) for row in value):
        for row in value:
            flatten(f"{prefix}.{row.get('id', len(out))}", row, out)
    else:
        out[prefix] = str(value)[:500]
    return out


class Tracker:
    """One MLflow run per role and data size; resumed by tags after a restart."""

    def __init__(self, uri: str, run_id: str, role: str, plan: dict, *, client: str | None = None):
        mlflow_client = _quiet_client()
        from mlflow.entities import Metric, Param, RunTag

        self._metric_type, self._tag_type = Metric, RunTag
        self.client = mlflow_client(tracking_uri=uri)
        self.uri, self.role, self.name = uri, role, client or role
        try:
            experiment = self.client.get_experiment_by_name(EXPERIMENT)
            experiment_id = (experiment.experiment_id if experiment is not None
                             else self.client.create_experiment(EXPERIMENT))
        except Exception as exc:
            msg = (f"MLflow tracking server {uri} is unreachable ({type(exc).__name__}); "
                   "start it with `macreduce federation tracking-server` or omit --tracking-uri")
            raise RuntimeError(msg) from exc
        tags = {"macreduce.run_id": run_id, "macreduce.role": role,
                "macreduce.client": self.name, "macreduce.data_size": plan["data_size"]}
        found = self.client.search_runs(
            [experiment_id], max_results=1,
            filter_string=" and ".join(f"tags.`{key}` = '{value}'" for key, value in tags.items()))
        if found:
            self.run_id = found[0].info.run_id
            self.client.update_run(self.run_id, status="RUNNING")
        else:
            if role != "coordinator":
                parent = self.client.search_runs(
                    [experiment_id], max_results=1,
                    filter_string=f"tags.`macreduce.run_id` = '{run_id}' and "
                                  "tags.`macreduce.role` = 'coordinator'")
                if parent:
                    tags["mlflow.parentRunId"] = parent[0].info.run_id
            short = run_id[:8]
            run = self.client.create_run(experiment_id, tags=tags,
                                         run_name=f"{plan['data_size']}-{short}-{self.name}")
            self.run_id = run.info.run_id
            params = flatten("", {key: plan[key] for key in plan if key != "clients"}, {})
            params.update(flatten("clients", plan["clients"], {}))
            items = list(params.items())
            for start in range(0, len(items), 100):
                self.client.log_batch(self.run_id, params=[
                    Param(key, value) for key, value in items[start:start + 100]])
        self.failures = 0
        self.sent = 0
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._send, daemon=True, name="macreduce-mlflow")
        self._thread.start()
        tqdm.write(f"MLflow: {self.role} {self.name} -> {uri} run {self.run_id}")
        tqdm.write("MLflow UI: open Model training (left sidebar), not GenAI; "
                   "hard-refresh the run after it finishes")

    def metrics(self, values: dict, step: int, timestamp: float | None = None):
        stamp = int(1000 * (timestamp if timestamp is not None else time.time()))
        rows = [self._metric_type(key, float(value), stamp, int(step))
                for key, value in values.items() if value is not None]
        if rows:
            self._queue.put(("metrics", rows))

    def series(self, rows: list[tuple[str, float, int, float]]):
        """(key, value, step, unix seconds) rows, e.g. one round's per-step losses."""
        metrics = [self._metric_type(key, float(value), int(1000 * stamp), int(step))
                   for key, value, step, stamp in rows if value is not None]
        if metrics:
            self._queue.put(("metrics", metrics))

    def tags(self, values: dict):
        self._queue.put(("tags", [self._tag_type(key, str(value)) for key, value in values.items()]))

    def artifact(self, path: Path):
        if Path(path).exists():
            self._queue.put(("artifact", str(path)))

    def _send(self):
        while (item := self._queue.get()) is not None:
            kind, payload = item
            for attempt in range(3):
                try:
                    if kind == "metrics":
                        for start in range(0, len(payload), 1000):
                            self.client.log_batch(self.run_id, metrics=payload[start:start + 1000])
                    elif kind == "tags":
                        self.client.log_batch(self.run_id, tags=payload)
                    else:
                        self.client.log_artifact(self.run_id, payload)
                    self.sent += 1
                    break
                except Exception as exc:  # noqa: BLE001 - counted and reported below
                    if attempt == 2:
                        self.failures += 1
                        tqdm.write(f"MLflow send failed ({kind}, {type(exc).__name__}: "
                                   f"{str(exc)[:120]}); {self.failures} failed so far, local "
                                   "JSONL is unaffected")
                    else:
                        time.sleep(2 * (attempt + 1))

    def close(self, status: str = "FINISHED", timeout: float = 120.0):
        self._queue.put(None)
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            tqdm.write(f"MLflow: {self._queue.qsize()} sends still queued after {timeout:.0f}s; "
                       "abandoning them (local JSONL is complete)")
        try:
            self.client.set_terminated(self.run_id, status=status)
        except Exception as exc:  # noqa: BLE001
            tqdm.write(f"MLflow: could not mark run {status} ({type(exc).__name__})")
        tqdm.write(f"MLflow: {self.role} {self.name} closed; {self.sent} sends, "
                   f"{self.failures} failed")


def mactop_row(line: str) -> dict | None:
    """One sample from `mactop --headless --format json --count 0` (one object per line)."""
    text = line.strip().lstrip("[,").rstrip("]").strip()
    if not text:
        return None
    try:
        sample = json.loads(text)
    except json.JSONDecodeError:
        return None
    soc = sample.get("soc_metrics") or {}
    memory = sample.get("memory") or {}
    network = sample.get("net_disk") or {}
    wifi = (sample.get("network_links") or {}).get("wifi") or {}
    battery = sample.get("battery") or {}
    stamp = sample.get("timestamp")
    row = {
        "t": datetime.fromisoformat(stamp).timestamp() if stamp else time.time(),
        "sys/power_total_w": soc.get("total_power"),
        "sys/power_gpu_w": soc.get("gpu_power"),
        "sys/power_cpu_w": soc.get("cpu_power"),
        "sys/power_ane_w": soc.get("ane_power"),
        "sys/power_dram_w": soc.get("dram_power"),
        "sys/gpu_active_pct": soc.get("gpu_active"),
        "sys/gpu_freq_mhz": soc.get("gpu_freq_mhz"),
        "sys/cpu_pct": sample.get("cpu_usage"),
        "sys/soc_temp_c": soc.get("soc_temp"),
        "sys/gpu_temp_c": soc.get("gpu_temp"),
        "sys/dram_bw_gbs": soc.get("dram_bw_combined_gbs"),
        "sys/thermal_level": THERMAL.get(sample.get("thermal_state")),
        "sys/memory_used_gb": None if memory.get("used") is None else memory["used"] / 1e9,
        "sys/swap_used_gb": None if memory.get("swap_used") is None else memory["swap_used"] / 1e9,
        "sys/net_in_mbps": None if network.get("in_bytes_per_sec") is None
        else 8 * network["in_bytes_per_sec"] / 1e6,
        "sys/net_out_mbps": None if network.get("out_bytes_per_sec") is None
        else 8 * network["out_bytes_per_sec"] / 1e6,
        "sys/wifi_tx_rate_mbps": wifi.get("tx_rate_mbps"),
        "sys/battery_pct": battery.get("percent"),
        "sys/on_ac_power": None if "on_ac_power" not in battery else int(bool(battery["on_ac_power"])),
    }
    return row


_WINDOW = 15
_WINDOW_KEYS = (
    "sys/power_total_w", "sys/power_gpu_w", "sys/power_ane_w", "sys/gpu_active_pct",
    "sys/memory_used_gb", "sys/soc_temp_c", "sys/thermal_level",
)


class SystemSampler:
    """mactop every 2 s (power, thermals, GPU, ANE, memory, network) into system.jsonl and MLflow."""

    def __init__(self, directory: Path, tracker: Tracker | None = None, *, machine: str = "host"):
        self.path = Path(directory) / "system.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tracker = tracker
        self.machine = machine
        self.energy_j = 0.0
        self.samples = 0
        self.status = "not started"
        self._last = None
        self._lock = threading.Lock()
        self._recent: deque = deque(maxlen=_WINDOW)
        self._process = None
        self._thread = None
        self._lockfile = None
        self._started = time.time()

    def start(self):
        if not self._claim_machine():
            self.status = "shared: another mactop on this Mac"
            tqdm.write("system metrics shared with the other process on this Mac; "
                       "this worker will not start a second mactop")
            if self.tracker is not None:
                self.tracker.tags({"telemetry.mactop": self.status})
            return self
        binary = shutil.which("mactop")
        if binary is None:
            self.status = "unavailable: mactop not on PATH (brew install mactop)"
            tqdm.write(f"system metrics {self.status}; power/energy/thermal series will be absent")
            if self.tracker is not None:
                self.tracker.tags({"telemetry.mactop": self.status})
            return self
        self._process = subprocess.Popen(  # noqa: S603
            [binary, "--headless", "--format", "json", "--count", "0",
             "--interval", str(SAMPLE_MS)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self._thread = threading.Thread(target=self._read, daemon=True, name="macreduce-mactop")
        self._thread.start()
        self.status = "running"
        if self.tracker is not None:
            self.tracker.tags({"telemetry.mactop": "running", "telemetry.sample_ms": SAMPLE_MS})
        return self

    def _claim_machine(self) -> bool:
        path = Path(tempfile.gettempdir()) / f"macreduce-mactop-{self.machine}.lock"
        handle = path.open("a")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return False
        self._lockfile = handle
        return True

    def joules(self) -> float | None:
        with self._lock:
            return self.energy_j if self.samples >= 2 else None

    def window(self) -> dict:
        """Means over the last ~30 s of samples. Missing series stay absent, not zero."""
        with self._lock:
            rows = list(self._recent)
        out = {}
        for key in _WINDOW_KEYS:
            values = [row[key] for row in rows if row.get(key) is not None]
            if values:
                out["sys_" + key.split("/", 1)[1]] = sum(values) / len(values)
        return out

    def _read(self):
        pending, flushed = [], time.monotonic()
        with self.path.open("a") as log:
            for line in self._process.stdout:
                row = mactop_row(line)
                if row is None:
                    continue
                with self._lock:
                    power = row.get("sys/power_total_w")
                    if self._last is not None and power is not None and self._last[1] is not None:
                        self.energy_j += 0.5 * (power + self._last[1]) * max(0.0, row["t"] - self._last[0])
                    self._last = (row["t"], power)
                    self.samples += 1
                    row["sys/energy_total_j"] = self.energy_j if self.samples >= 2 else None
                    self._recent.append(row)
                log.write(json.dumps(row) + "\n")
                pending.append(row)
                if time.monotonic() - flushed >= FLUSH_S:
                    log.flush()
                    self._flush(pending)
                    pending, flushed = [], time.monotonic()
            self._flush(pending)

    def _flush(self, rows):
        if self.tracker is None or not rows:
            return
        series = []
        for row in rows:
            step = int(row["t"] - self._started)
            series += [(key, value, step, row["t"]) for key, value in row.items()
                       if key != "t" and value is not None]
        self.tracker.series(series)

    def stop(self) -> dict:
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self.status == "running":
            # mactop emits nothing while another mactop holds the sampler on the same Mac
            self.status = "stopped" if self.samples else "no samples (another mactop running?)"
        if self.tracker is not None:
            self.tracker.tags({"telemetry.mactop": self.status})
        if self._lockfile is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(self._lockfile.fileno(), fcntl.LOCK_UN)
            self._lockfile.close()
            self._lockfile = None
        summary = {"status": self.status, "samples": self.samples,
                   "energy_total_j": self.joules(),
                   "seconds": time.time() - self._started, "scope": "system-wide (mactop)"}
        if self.tracker is not None and summary["energy_total_j"] is not None:
            self.tracker.metrics({"summary/energy_total_j": summary["energy_total_j"],
                                  "summary/power_avg_w": summary["energy_total_j"] / summary["seconds"]},
                                 step=0)
        return summary
