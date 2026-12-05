"""
Pinned Flower transport adapter with MacReduce authentication/recovery rules.

Flower owns RPC and concurrent dispatch. MacReduce owns logical identities,
fixed-cohort commits, finite float32 arrays and durable local trainer state.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import math
import secrets
import shutil
import threading
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from flwr.client import Client
from flwr.common import (
    Code,
    FitIns,
    FitRes,
    GetPropertiesIns,
    GetPropertiesRes,
    Status,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.compat.client.app import start_client_internal
from flwr.compat.server.grpc_bidi.grpc_server import start_grpc_server
from flwr.server import Server, SimpleClientManager
from flwr.server.strategy import FedAvg
from tqdm import tqdm

from macreduce.cluster.artifacts import CONTROL_RESPONSE_BYTES, MAX_ARTIFACT_BYTES
from macreduce.cluster.coordinator import atomic_write

from .plan import (
    capture_tailscale,
    client_spec,
    fingerprint,
    format_tailscale,
    local_steps_for,
    round_learning_rate,
)
from .state import RunState, tensor_digest
from .wire import decode, encode, layout, pack_encoded, quantize_delta, unpack_encoded


def check_flower_version():
    if version("flwr") != "1.43.0":
        raise RuntimeError("transport requires flwr==1.43.0; synchronize the federation extra")


def _say(message: str) -> None:
    tqdm.write(message)


def _on_tailnet(address: str) -> bool:
    return address.rsplit(":", 1)[0] not in {"127.0.0.1", "localhost", "::1"}


def _record_tailscale(directory: Path, event: str) -> dict:
    snapshot = capture_tailscale()
    snapshot["event"] = event
    snapshot["captured_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with (directory / "tailscale.jsonl").open("a") as log:
        log.write(json.dumps(snapshot, allow_nan=False) + "\n")
    _say(format_tailscale(snapshot))
    return snapshot


def _tailscale_totals(snapshot: dict) -> dict:
    peers = snapshot.get("peers") or []
    if not snapshot.get("available") or not peers:
        return {}
    rx = [row.get("rx_bytes") for row in peers]
    tx = [row.get("tx_bytes") for row in peers]
    totals = {"net/peers_direct": sum(row["path"] == "direct" for row in peers),
              "net/peers_relayed": sum(row["path"] in ("derp", "peer-relay") for row in peers)}
    if all(value is not None for value in rx + tx):
        totals["rx"], totals["tx"] = sum(rx), sum(tx)
    return totals


def _tailscale_metrics(snapshot: dict, previous: dict | None) -> tuple[dict, dict]:
    """Path counts and overlay MB moved since the previous snapshot."""
    totals = _tailscale_totals(snapshot)
    metrics = {key: value for key, value in totals.items() if key.startswith("net/")}
    if previous and "rx" in totals and "rx" in previous:
        metrics["net/tailscale_rx_mb"] = max(0, totals["rx"] - previous["rx"]) / 1e6
        metrics["net/tailscale_tx_mb"] = max(0, totals["tx"] - previous["tx"]) / 1e6
    return metrics, totals


def _norm(tree: dict) -> float:
    return math.sqrt(sum(float(np.square(np.asarray(value, dtype=np.float64)).sum())
                         for value in tree.values()))


def _clock(seconds) -> str:
    value = max(0, round(float(seconds)))
    minutes, rest = divmod(value, 60)
    if minutes:
        return f"{minutes}m{rest:02d}s"
    return f"{rest}s"


class _Pulse:
    """Elapsed-seconds bar while Flower blocks on the other Macs."""

    def __init__(self, desc: str, total=None):
        self._stop = threading.Event()
        self._bar = tqdm(total=total, desc=desc, unit="s", leave=False, dynamic_ncols=True)
        self._thread = None
        if not self._bar.disable:
            self._thread = threading.Thread(
                target=self._run, daemon=True, name="macreduce-progress")
            self._thread.start()

    def _run(self):
        while not self._stop.wait(1.0):
            if self._bar.total is not None and self._bar.n >= self._bar.total:
                self._bar.total = self._bar.n + 15
            self._bar.update(1)

    def stop(self):
        self._stop.set()
        self._bar.colour = "green"
        self._bar.close()


def signed(body, token):
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    mac = hmac.new(token.encode(), raw.encode(), hashlib.sha256).hexdigest()
    return json.dumps({"body": raw, "mac": mac})


def verified(raw, token):
    if not isinstance(raw, str) or len(raw.encode()) > CONTROL_RESPONSE_BYTES:
        raise ValueError("invalid signed envelope size")
    envelope = json.loads(raw)
    body = envelope["body"]
    expected = hmac.new(token.encode(), body.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, envelope["mac"]):
        raise ValueError("authentication failed")
    return json.loads(body)


def decode_parameters(parameters, names, schema, dtypes=None):
    """Bound/validate NPY headers before Flower/NumPy allocates array buffers."""
    expected = dtypes or {name: np.dtype(np.float32) for name in names}
    if len(parameters.tensors) != len(names):
        raise ValueError("tensor count differs from the adapter")
    if sum(map(len, parameters.tensors)) > MAX_ARTIFACT_BYTES:
        raise ValueError("adapter exceeds the 64 MiB tensor cap")
    for key, raw in zip(names, parameters.tensors, strict=True):
        stream = io.BytesIO(raw)
        version = np.lib.format.read_magic(stream)
        reader = { (1, 0): np.lib.format.read_array_header_1_0,
                   (2, 0): np.lib.format.read_array_header_2_0 }.get(version)
        if reader is None:
            raise ValueError("unsupported NPY header")
        shape, fortran, dtype = reader(stream)
        if (np.dtype(dtype) != np.dtype(expected[key]) or list(shape) != schema[key] or fortran
                or math.prod(shape) * dtype.itemsize != len(raw) - stream.tell()):
            raise ValueError("invalid tensor dtype/shape/length")
    arrays = parameters_to_ndarrays(parameters)
    if not all(np.isfinite(value).all() for value in arrays if np.issubdtype(value.dtype, np.floating)):
        raise ValueError("adapter contains nonfinite values")
    return dict(zip(names, arrays, strict=True))


class PersistentClient(Client):
    def __init__(self, backend, plan, name, data_hash, root: Path, token):
        check_flower_version()
        self.backend, self.plan, self.name = backend, plan, name
        self.spec = client_spec(plan, name)
        self.data_hash, self.root, self.token = data_hash, Path(root), token
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / "worker.json"
        self.meta = json.loads(path.read_text()) if path.exists() else None
        if self.meta is not None:
            if (self.meta["plan_hash"] != fingerprint(plan) or self.meta["client"] != name
                    or self.meta["data_hash"] != data_hash):
                raise ValueError("worker checkpoint identity differs; use a new output directory")
            self.backend.restore(self.root / self.meta.get("generation", "initial"))
        self.residual = self._load_residual()
        self.observe_tailscale = False
        self.tracking_uri = None
        self.tracker = None
        self.sampler = None
        self._sent_at = None
        self._tailscale_last = None

    def _adapter_schema(self):
        snapshot = self.backend.snapshot()
        return {name: list(value.shape) for name, value in snapshot.items()}, list(snapshot)

    def _wire_layout(self):
        schema, _ = self._adapter_schema()
        return layout(schema, self.plan["wire"])

    def _load_residual(self):
        if self.meta is None:
            return None
        path = self.root / self.meta.get("generation", "initial") / "residual.npz"
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as archive:
            return {name: archive[name].astype(np.float32) for name in archive.files}

    def _prune(self):
        keep = self.plan["keep_generations"]
        rounds = sorted(path for path in self.root.glob("round-*") if path.is_dir())
        current = self.meta.get("generation") if self.meta else None
        for stale in rounds[:-keep]:
            if stale.name != current:
                shutil.rmtree(stale)

    def _request(self, config, op):
        body = verified(config["envelope"], self.token)
        if (body["op"] != op or body["plan_hash"] != fingerprint(self.plan)
                or body["data_hash"] != self.data_hash):
            raise ValueError("coordinator operation/plan/data mismatch")
        version = body["version"]
        if self.meta is None:
            if version != 0:
                raise ValueError("client optimizer checkpoint missing for resumed run")
            self.meta = {"run_id": body["run_id"], "client": self.name,
                         "plan_hash": body["plan_hash"], "data_hash": self.data_hash,
                         "prepared_version": None}
            self.backend.save(self.root / "initial")
            atomic_write(self.root / "worker.json", json.dumps(self.meta).encode())
        if self.meta["run_id"] != body["run_id"]:
            raise ValueError("coordinator run changed; use a new worker output directory")
        previous = self.meta["prepared_version"]
        if previous not in (version, version - 1) and not (previous is None and version == 0):
            raise ValueError("worker optimizer/sampler state does not match the global version")
        return body

    def _observe(self, run_id: str):
        from .tracking import SystemSampler, Tracker

        if self.tracker is None and self.tracking_uri is not None:
            self.tracker = Tracker(self.tracking_uri, run_id, "worker", self.plan, client=self.name)
        if self.sampler is None:
            self.sampler = SystemSampler(
                self.root, self.tracker, machine=self.spec["machine"]).start()

    def close_tracking(self, status="FINISHED"):
        summary = self.sampler.stop() if self.sampler is not None else None
        if summary is not None:
            atomic_write(self.root / "system-summary.json", json.dumps(summary).encode())
        from macreduce.observe.plots import write_federation_figures

        write_federation_figures(self.root)
        if self.tracker is not None:
            for name in ("worker.json", "system-summary.json", "system.jsonl",
                         "steps.jsonl", "tailscale.jsonl"):
                self.tracker.artifact(self.root / name)
            self.tracker.close(status)
        self.tracker = self.sampler = None

    def _log_round(self, current, metrics, steps, extra):
        with (self.root / "steps.jsonl").open("a") as log:
            for row in steps:
                log.write(json.dumps({"round": current, **row}, allow_nan=False) + "\n")
        if self.tracker is None:
            return
        series = []
        for row in steps:
            seconds = row["seconds"]
            for key, value in (("train/loss", row["loss"]),
                               ("train/learning_rate", row["learning_rate"]),
                               ("train/grad_norm", row["grad_norm"]),
                               ("train/step_seconds", seconds),
                               ("train/tokens_per_second",
                                row["tokens"] / seconds if seconds > 0 else None)):
                series.append((key, value, row["update"], row["t"]))
        self.tracker.series(series)
        compute = metrics.get("compute_s")
        peak = metrics.get("peak_memory_bytes")
        self.tracker.metrics({
            "round/loss": metrics.get("loss"), "round/tokens": metrics.get("tokens"),
            "round/compute_s": compute, "round/encode_s": metrics.get("encode_s"),
            "round/tokens_per_second": metrics["tokens"] / compute if compute else None,
            "round/peak_memory_gb": None if peak is None else peak / 1e9,
            "round/process_maxrss_bytes": metrics.get("process_maxrss_bytes"),
            "round/update_bytes": metrics.get("encoded_bytes"), **extra}, step=current)

    def get_properties(self, ins):
        body = self._request(ins.config, "hello")
        self._observe(body["run_id"])
        response = {**body, "op": "ready", "client": self.name,
                    "device": self.spec["device"], "backend_ready": True}
        _say(f"{self.name}: hello version {body['version']}/{self.plan['rounds']}")
        return GetPropertiesRes(Status(Code.OK, "ready"), {"envelope": signed(response, self.token)})

    def fit(self, ins):
        request = self._request(ins.config, "fit")
        if request["client"] != self.name:
            raise ValueError("fit request is for a different client")
        schema, names = self._adapter_schema()
        form = layout(schema, self.plan["wire"])
        encoded_start = decode_parameters(ins.parameters, form.names, form.shapes, form.dtypes)
        digest = tensor_digest(form.names, [encoded_start[key] for key in form.names])
        if digest != request["start_hash"]:
            raise ValueError("broadcast checksum mismatch")
        start = decode(encoded_start, self.plan["wire"], schema)
        version = request["version"]
        current, total = version + 1, self.plan["rounds"]
        if self.meta["prepared_version"] == version:
            if self.meta["start_hash"] != digest:
                raise ValueError("conflicting replay of an already prepared round")
            directory = self.root / self.meta["generation"]
            raw = (directory / "delta.npz").read_bytes()
            if hashlib.sha256(raw).hexdigest() != self.meta["delta_file_hash"]:
                raise ValueError("pending update checksum mismatch")
            encoded = unpack_encoded(raw, form.names)
            metrics = self.meta["metrics"]
            _say(f"{self.name}: replaying round {current}/{total}")
        else:
            baseline = self.root / self.meta.get("generation", "initial")
            fit_started = time.time()
            joules = self.sampler.joules() if self.sampler is not None else None
            try:
                steps = int(request["local_steps"])
                rate = request.get("learning_rate")
                _say(f"{self.name}: round {current}/{total} training "
                     f"{steps} local steps")
                after, metrics = self.backend.train_round(
                    start, steps=steps, learning_rate=None if rate is None else float(rate))
                delta = {key: np.asarray(after[key] - start[key], dtype=np.float32) for key in names}
                encode_started = time.perf_counter()
                encoded, self.residual = quantize_delta(delta, self.residual, self.plan["wire"])
                raw = pack_encoded(encoded)
                encode_s = time.perf_counter() - encode_started
                save_started = time.perf_counter()
                directory = self.root / f"round-{version:06d}"
                self.backend.save(directory)
                atomic_write(directory / "delta.npz", raw)
                np.savez(directory / "residual.npz", **self.residual)
                metrics = {**metrics, "client": self.name, "wire": self.plan["wire"],
                           "encoded_bytes": len(raw), "encode_s": encode_s,
                           "local_steps": steps, "learning_rate": rate}
                if self.sampler is not None:
                    metrics.update({key: value for key, value in self.sampler.window().items()
                                    if value is not None})
                    later = self.sampler.joules()
                    if joules is not None and later is not None:
                        metrics["energy_j"] = later - joules
                extra = {"round/checkpoint_s": time.perf_counter() - save_started,
                         "round/delta_norm": _norm(delta),
                         "round/ef_residual_norm": _norm(self.residual) if self.residual else None,
                         "round/local_steps": steps,
                         "round/idle_s": None if self._sent_at is None
                         else fit_started - self._sent_at}
                if joules is not None and self.sampler.joules() is not None:
                    extra["round/energy_j"] = self.sampler.joules() - joules
                    extra["round/joules_per_token"] = extra["round/energy_j"] / metrics["tokens"]
                candidate = {**self.meta, "prepared_version": version, "start_hash": digest,
                             "generation": directory.name, "metrics": metrics,
                             "delta_file_hash": hashlib.sha256(raw).hexdigest()}
                atomic_write(self.root / "worker.json", json.dumps(candidate, allow_nan=False).encode())
                self.meta = candidate
                self._prune()
            except Exception:
                self.backend.restore(baseline)
                self.residual = self._load_residual()
                raise
            peak = metrics.get("peak_memory_bytes")
            peak_s = "" if peak is None else f" peak={int(peak) / 1e9:.2f}GB"
            compute = metrics.get("compute_s")
            compute_s = "?" if compute is None else f"{float(compute):.1f}s"
            _say(f"{self.name}: round {current}/{total} compute={compute_s} "
                 f"loss={float(metrics['loss']):.4f} tokens={metrics['tokens']} "
                 f"encoded={metrics['encoded_bytes']}B{peak_s}; sending")
            self._log_round(current, metrics, getattr(self.backend, "last_steps", []), extra)
        arrays = [encoded[key] for key in form.names]
        metrics = {**metrics, "client": self.name}
        peak = metrics.get("peak_memory_bytes")
        if type(peak) is not int or peak < 1:
            raise ValueError("local trainer must report this client's peak_memory_bytes")
        response = {**request, "op": "update", "client": self.name,
                    "delta_hash": tensor_digest(form.names, arrays), "metrics": metrics}
        examples = (self.spec["microbatch"] * self.spec["accumulation"]
                    * int(request["local_steps"]))
        _say(f"{self.name}: update sent; idle until next hello")
        if self.observe_tailscale:
            snapshot = _record_tailscale(self.root, f"round-{current}")
            network, self._tailscale_last = _tailscale_metrics(snapshot, self._tailscale_last)
            if self.tracker is not None:
                self.tracker.metrics(network, step=current)
        self._sent_at = time.time()
        return FitRes(Status(Code.OK, "prepared"), ndarrays_to_parameters(arrays), examples,
                      {"envelope": signed(response, self.token),
                       "client": self.name,
                       "peak_memory_bytes": float(peak)})


class FixedCohort(FedAvg):
    def __init__(self, state: RunState, token):
        check_flower_version()
        self.state, self.token = state, token
        self.expected = {row["id"] for row in state.plan["clients"]}
        self.assignments = {}
        self._hello_s = 0.0
        self._join_s = 0.0
        self._fit_started = None
        self._pulse = None
        self._barriers = []
        self.observe_tailscale = False
        self.evaluator = None
        self.tracker = None
        self._eval_mlflow = set()
        self._tailscale_last = None
        self._committed_at = None
        self._tokens = sum(row["metrics"]["tokens"] for receipts in state.meta["receipts"].values()
                           for row in receipts.values())
        self._round_bar = tqdm(
            total=state.plan["rounds"], initial=state.version, desc="rounds",
            unit="round", dynamic_ncols=True)
        encoded = encode(state.adapter, state.plan["wire"])
        form = layout(state.meta["schema"], state.plan["wire"])
        super().__init__(fraction_evaluate=0, min_fit_clients=len(self.expected),
                         min_available_clients=len(self.expected), accept_failures=False,
                         initial_parameters=ndarrays_to_parameters(
                             [encoded[name] for name in form.names]))

    def _body(self, op):
        return {"op": op, "run_id": self.state.meta["run_id"], "version": self.state.version,
                "plan_hash": self.state.plan_hash, "data_hash": self.state.meta["data_hash"],
                "nonce": secrets.token_hex(16)}

    def _stop_pulse(self):
        if self._pulse is not None:
            self._pulse.stop()
            self._pulse = None

    def _close_bars(self):
        self._stop_pulse()
        if self._round_bar is not None:
            self._round_bar.close()
            self._round_bar = None

    def _log_round(self, summary, previous, eta_s):
        now = time.time()
        wall = None if self._committed_at is None else now - self._committed_at
        self._committed_at = now
        if self.tracker is None:
            return
        clients = summary["clients"]
        tokens = sum(row["tokens"] for row in clients.values())
        self._tokens += tokens
        computes = [row["compute_s"] for row in clients.values() if row["compute_s"] is not None]
        losses = [(row["loss"], row["tokens"]) for row in clients.values() if row["loss"] is not None]
        values = {
            "round/barrier_s": summary["barrier_s"], "round/hello_s": summary["hello_s"],
            "round/join_s": summary["join_s"],
            "round/commit_s": summary["commit_s"], "round/wall_s": wall,
            "round/loss_mean": sum(loss * count for loss, count in losses)
            / sum(count for _, count in losses) if losses else None,
            "round/straggler_gap_s": max(computes) - min(computes) if computes else None,
            "round/payload_bytes_total": sum(row["serialized_tensor_bytes"]
                                             for row in clients.values()),
            "round/global_update_norm": _norm({key: self.state.adapter[key] - previous[key]
                                               for key in previous}),
            "progress/tokens_total": self._tokens, "progress/eta_s": eta_s,
        }
        for name, row in clients.items():
            busy = sum(row[key] or 0.0 for key in ("compute_s", "encode_s"))
            values[f"client/{name}/compute_s"] = row["compute_s"]
            values[f"client/{name}/loss"] = row["loss"]
            values[f"client/{name}/peak_memory_bytes"] = row["peak_memory_bytes"]
            values[f"client/{name}/process_maxrss_bytes"] = row.get("process_maxrss_bytes")
            values[f"client/{name}/barrier_idle_s"] = (summary["barrier_s"] - busy
                                                       if row["compute_s"] is not None else None)
            values[f"client/{name}/local_steps"] = row.get("local_steps")
            values[f"client/{name}/weight"] = row.get("weight")
        agg = summary.get("aggregate") or {}
        if agg:
            values["round/tau_eff"] = agg.get("tau_eff")
            values["round/fednova_cosine_vs_fedavg"] = agg.get("cosine_vs_fedavg")
            values["round/fednova_norm_ratio"] = agg.get("norm_ratio_vs_fedavg")
            values["round/fedavg_update_norm"] = agg.get("fedavg_update_norm")
            values["round/applied_update_norm"] = agg.get("applied_update_norm")
        if "tailscale" in summary:
            network, self._tailscale_last = _tailscale_metrics(summary["tailscale"],
                                                               self._tailscale_last)
            values.update(network)
        self.tracker.metrics(values, step=summary["version"])
        from .evaluate import publish_evaluations

        self._eval_mlflow = publish_evaluations(
            self.tracker, self.state.root, self._eval_mlflow)

    def configure_fit(self, server_round, parameters, client_manager):
        self._stop_pulse()
        timeout = self.state.plan["round_timeout"]
        need = len(self.expected)
        current, total = self.state.version + 1, self.state.plan["rounds"]
        deadline = time.monotonic() + timeout
        join_started = time.perf_counter()
        bar = tqdm(total=need, desc=f"round {current}/{total} clients", unit="mac",
                   leave=False, dynamic_ncols=True)
        try:
            while not client_manager.wait_for(
                    need, timeout=min(10.0, max(0.0, deadline - time.monotonic()))):
                if time.monotonic() >= deadline:
                    raise RuntimeError("fixed cohort did not connect; no round was committed")
                bar.n = min(len(client_manager.all()), need)
                bar.set_postfix_str(f"{_clock(deadline - time.monotonic())} left")
                bar.refresh()
            bar.n = need
            bar.colour = "green"
            bar.refresh()
        finally:
            bar.close()
        self._join_s = time.perf_counter() - join_started
        hello_started = time.perf_counter()
        proxies = list(client_manager.all().values())
        if len(proxies) != len(self.expected):
            raise RuntimeError("unexpected additional clients; refusing ambiguous cohort")
        challenge = self._body("hello")
        by_name = {}
        for proxy in proxies:
            reply = proxy.get_properties(GetPropertiesIns({"envelope": signed(challenge, self.token)}),
                                         timeout=timeout, group_id=server_round)
            body = verified(reply.properties["envelope"], self.token)
            name = body["client"]
            spec = client_spec(self.state.plan, name)
            if (reply.status.code != Code.OK or body != {**challenge, "op": "ready",
                    "client": name, "device": spec["device"], "backend_ready": True}
                    or name in by_name):
                raise ValueError("invalid/duplicate client readiness identity")
            by_name[name] = proxy
        if set(by_name) != self.expected:
            raise RuntimeError("fixed cohort is incomplete")
        jobs = []
        self.assignments = {}
        for name, proxy in by_name.items():
            form = layout(self.state.meta["schema"], self.state.plan["wire"])
            sent = decode_parameters(parameters, form.names, form.shapes, form.dtypes)
            digest = tensor_digest(form.names, [sent[key] for key in form.names])
            steps = local_steps_for(self.state.plan, name, current)
            body = {**self._body("fit"), "client": name, "start_hash": digest,
                    "local_steps": steps}
            if self.state.plan.get("heterogeneous"):
                body["learning_rate"] = round_learning_rate(self.state.plan, self.state.version)
            self.assignments[proxy.cid] = body
            jobs.append((proxy, FitIns(parameters, {"envelope": signed(body, self.token)})))
        self._hello_s = time.perf_counter() - hello_started
        self._fit_started = time.perf_counter()
        ks = [f"{name} K={local_steps_for(self.state.plan, name, current)}"
              for name in sorted(by_name)]
        _say(f"round {current}/{total}: dispatched {', '.join(sorted(by_name))} "
             f"join {_clock(self._join_s)} hello {_clock(self._hello_s)}; "
             f"{', '.join(ks)} aggregate={self.state.plan.get('aggregate', 'fedavg')} "
             f"wire={self.state.plan['wire']}")
        expected = None
        if self._barriers:
            expected = max(1, round(sum(self._barriers) / len(self._barriers)))
        self._pulse = _Pulse(f"round {current}/{total} waiting", total=expected)
        return jobs

    def aggregate_fit(self, _server_round, results, failures):
        self._stop_pulse()
        if failures or len(results) != len(self.expected):
            raise RuntimeError("round failed/incomplete; stop and resume the uncommitted version")
        updates = {}
        for proxy, result in results:
            request = self.assignments[proxy.cid]
            response = verified(result.metrics["envelope"], self.token)
            name = request["client"]
            base = {k: response[k] for k in request}
            if result.status.code != Code.OK or base != {**request, "op": "update"}:
                raise ValueError("update identity/authentication mismatch")
            form = layout(self.state.meta["schema"], self.state.plan["wire"])
            encoded = decode_parameters(result.parameters, form.names, form.shapes, form.dtypes)
            digest = tensor_digest(form.names, [encoded[key] for key in form.names])
            if response["delta_hash"] != digest or name in updates:
                raise ValueError("conflicting or duplicate client update")
            tokens = response["metrics"]["tokens"]
            if type(tokens) is not int or tokens < 1:
                raise ValueError("invalid supervised-token count")
            metrics = dict(response["metrics"])
            if metrics.get("client") not in (None, name) or response["client"] != name:
                raise ValueError("update metrics are not from the assigned client")
            peak = metrics.get("peak_memory_bytes")
            if type(peak) is not int or peak < 1:
                raise ValueError("missing per-client peak_memory_bytes")
            wire_peak = result.metrics.get("peak_memory_bytes")
            wire_client = result.metrics.get("client")
            if wire_client not in (None, name):
                raise ValueError("FitRes client label does not match the assigned client")
            if wire_peak is not None and abs(float(wire_peak) - peak) > 0.5:
                raise ValueError("FitRes peak disagrees with the signed client peak")
            metrics["client"] = name
            delta = decode(encoded, self.state.plan["wire"], self.state.meta["schema"])
            updates[name] = (delta, {"delta_hash": digest, "metrics": metrics,
                                    "serialized_tensor_bytes": sum(map(len, result.parameters.tensors))})
        barrier_s = 0.0 if self._fit_started is None else time.perf_counter() - self._fit_started
        commit_started = time.perf_counter()
        previous = self.state.adapter
        self.state.commit(updates)
        commit_s = time.perf_counter() - commit_started
        summary = {
            "version": self.state.version,
            "committed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "barrier_s": barrier_s, "join_s": self._join_s, "hello_s": self._hello_s,
            "clients": {
                name: {
                    "tokens": receipt["metrics"]["tokens"],
                    "local_steps": receipt["metrics"].get("local_steps"),
                    "weight": client_spec(self.state.plan, name)["weight"],
                    "loss": receipt["metrics"].get("loss"),
                    "compute_s": receipt["metrics"].get("compute_s"),
                    "encode_s": receipt["metrics"].get("encode_s"),
                    "encoded_bytes": receipt["metrics"].get("encoded_bytes"),
                    "serialized_tensor_bytes": receipt["serialized_tensor_bytes"],
                    "peak_memory_bytes": receipt["metrics"]["peak_memory_bytes"],
                    "process_maxrss_bytes": receipt["metrics"].get("process_maxrss_bytes"),
                    "compute_dtype": (receipt["metrics"].get("placement") or {}).get("compute_dtype"),
                    "ane_compress": (receipt["metrics"].get("placement") or {}).get("ane_compress"),
                    "energy_j": receipt["metrics"].get("energy_j"),
                    "sys_gpu_active_pct": receipt["metrics"].get("sys_gpu_active_pct"),
                    "sys_power_gpu_w": receipt["metrics"].get("sys_power_gpu_w"),
                    "sys_power_ane_w": receipt["metrics"].get("sys_power_ane_w"),
                    "sys_memory_used_gb": receipt["metrics"].get("sys_memory_used_gb"),
                    "sys_soc_temp_c": receipt["metrics"].get("sys_soc_temp_c"),
                }
                for name, (_, receipt) in updates.items()
            },
        }
        if self.observe_tailscale:
            paths = _record_tailscale(self.state.root, f"round-{self.state.version}")
            summary["tailscale"] = {
                "available": paths.get("available"),
                "self": paths.get("self"),
                "backend_state": paths.get("backend_state"),
                "peers": paths.get("peers") or [],
                "reason": paths.get("reason"),
            }
        if getattr(self.state, "last_aggregate", None):
            summary["aggregate"] = self.state.last_aggregate
        if self.evaluator is not None:
            summary["evaluation_queued"] = [
                {"split": split, "batches": batches}
                for split, batches in self.evaluator.submit(self.state.version, self.state.adapter)]
        summary["commit_s"] = commit_s
        with (self.state.root / "rounds.jsonl").open("a") as log:
            log.write(json.dumps(summary, allow_nan=False) + "\n")
        self._barriers.append(barrier_s)
        left = self.state.plan["rounds"] - self.state.version
        mean = sum(self._barriers) / len(self._barriers)
        self._log_round(summary, previous, mean * left)
        eta = "done" if left == 0 else f"remaining ~{_clock(mean * left)} ({left} rounds)"
        parts = []
        for name, row in sorted(summary["clients"].items()):
            compute = "?" if row["compute_s"] is None else f"{float(row['compute_s']):.1f}s"
            loss = "?" if row["loss"] is None else f"{float(row['loss']):.4f}"
            k = row.get("local_steps")
            k_s = "" if k is None else f" K={k}"
            parts.append(f"{name}{k_s} compute={compute} loss={loss} tok={row['tokens']} "
                         f"wire={row['serialized_tensor_bytes']}")
        _say(f"committed global version {self.state.version}/{self.state.plan['rounds']} "
             f"barrier={_clock(barrier_s)} join={_clock(self._join_s)} "
             f"hello={_clock(self._hello_s)} | "
             f"{' | '.join(parts)} | {eta}")
        if self._round_bar is not None:
            self._round_bar.set_postfix_str(f"barrier={_clock(barrier_s)} {eta}")
            self._round_bar.update(1)
            if left == 0:
                self._round_bar.colour = "green"
        encoded = encode(self.state.adapter, self.state.plan["wire"])
        form = layout(self.state.meta["schema"], self.state.plan["wire"])
        return (ndarrays_to_parameters([encoded[name] for name in form.names]),
                {"global_version": self.state.version})


def finish(state: RunState, evaluator=None, tracker=None):
    """Wait for queued evaluations, then upload the run's records and close the MLflow run."""
    if evaluator is not None:
        _say(f"data {state.plan['data_size']}: waiting for queued evaluations "
             "(full validation + test take about 20 minutes on the M4 Air)")
        evaluator.close()
        _say(f"evaluations written to {state.root / 'evaluations.jsonl'}")
        if tracker is not None:
            from .evaluate import publish_evaluations

            publish_evaluations(tracker, state.root)
    if tracker is not None:
        for name in ("rounds.jsonl", "evaluations.jsonl", "tailscale.jsonl", "state.json"):
            tracker.artifact(state.root / name)
        tracker.close("FINISHED")


def serve(state: RunState, address: str, token: str, evaluator=None, tracker=None, *,
          wait=True):
    """Run the remaining rounds. ``wait=False`` leaves evaluations running for ``finish``."""
    manager = SimpleClientManager()
    strategy = FixedCohort(state, token)
    strategy.observe_tailscale = _on_tailnet(address)
    strategy.evaluator = evaluator
    strategy.tracker = tracker
    server = Server(client_manager=manager, strategy=strategy)
    server.set_max_workers(len(strategy.expected))
    grpc_server = start_grpc_server(manager, address, max_message_length=MAX_ARTIFACT_BYTES,
                                    max_concurrent_workers=max(8, len(strategy.expected) * 2))
    remaining = state.plan["rounds"] - state.version
    _say(f"Flower coordinator listening on {address}; mode={state.plan['mode']}; "
         f"version={state.version}/{state.plan['rounds']}; "
         f"clients={','.join(sorted(strategy.expected))}; "
         f"wire={state.plan['wire']}; local_steps={state.plan['local_steps']}; "
         f"aggregate={state.plan.get('aggregate', 'fedavg')}; "
         f"shard={state.plan.get('shard', 'equal')}; "
         f"heterogeneous={state.plan.get('heterogeneous', False)}")
    try:
        if evaluator is not None:
            evaluator.start()
            if state.version == 0:
                evaluator.submit(0, state.adapter)
            else:
                evaluator.resubmit(state.version)
            spec = state.plan["evaluation"]
            _say(f"evaluation: validation subset ({spec['val_batches']} batches) every "
                 f"{spec['every_rounds']} rounds; full validation + test after round "
                 f"{state.plan['rounds']}; separate process, does not block rounds")
        if strategy.observe_tailscale:
            _record_tailscale(state.root, "listen")
        if remaining:
            _say(f"{remaining} rounds to run; start the workers now")
            server.fit(remaining, timeout=state.plan["round_timeout"])
        else:
            _say("no remaining rounds")
        _say("disconnecting workers")
        server.disconnect_all_clients(timeout=5)
        if strategy.observe_tailscale:
            _record_tailscale(state.root, "finished")
        _say(f"finished committed version {state.version}/{state.plan['rounds']}")
        if wait:
            finish(state, evaluator, tracker)
    except BaseException:
        if evaluator is not None:
            evaluator.terminate()
        if tracker is not None:
            tracker.close("FAILED")
        raise
    finally:
        strategy._close_bars()
        if wait and evaluator is not None:
            evaluator.terminate()
        grpc_server.stop(grace=0).wait(timeout=5)


def client_session(client, address):
    # Pinned core avoids the deprecated wrapper's unconditional telemetry
    # threads (including platform subprocesses/forks during active gRPC on macOS).
    start_client_internal(server_address=address, node_config={}, client=client,
                          grpc_max_message_length=MAX_ARTIFACT_BYTES,
                          insecure=True, max_retries=0)


def connect(client: PersistentClient, address: str, *, reconnect_seconds=60):
    import grpc

    deadline = None
    previous_version = None
    _say(f"{client.name}: connecting to {address}")
    client.observe_tailscale = _on_tailnet(address)
    if client.observe_tailscale:
        _record_tailscale(client.root, "connect")
    while True:
        try:
            client_session(client, address)
        except grpc.RpcError as exc:
            version = (client.meta or {}).get("prepared_version")
            if deadline is None or version != previous_version:
                deadline = time.monotonic() + reconnect_seconds
                previous_version = version
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("coordinator disconnected; checkpoint retained; restart explicitly") from None
            code = exc.code().name if hasattr(exc, "code") else type(exc).__name__
            _say(f"{client.name}: coordinator dropped ({code}); retrying, "
                 f"checkpoint kept ({_clock(left)} reconnect budget)")
            time.sleep(2)
        else:
            version = (client.meta or {}).get("prepared_version")
            if version == client.plan["rounds"] - 1:
                _say(f"{client.name}: session ended after the final round ({version + 1})")
                return
            # A coordinator between data phases closes sessions before this phase's rounds.
            if deadline is None or version != previous_version:
                deadline = time.monotonic() + reconnect_seconds
                previous_version = version
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("coordinator ended the session before this run's final round; "
                                   "checkpoint retained; restart explicitly")
            _say(f"{client.name}: session ended at version {version}; waiting for this run's "
                 f"coordinator ({_clock(left)} budget)")
            time.sleep(2)
