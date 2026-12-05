"""Remote federation commands; explicit pilots, never implicit training."""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

from .local import CONTROLS
from .plan import MODES, bind_address, client_spec, data_identity, data_sizes, load_plan

DATA_SIZE_HELP = "data preset from the config: 4096, 12288, or both (4096 then 12288)"
LATER_PHASE_RECONNECT_S = 900
FEDERATION_SERVER_ENV = "MACREDUCE_FEDERATION_SERVER"


def add_parser(sub):
    parser = sub.add_parser("federation", help="Flower-based federation over Tailscale")
    actions = parser.add_subparsers(dest="federation_action", required=True)
    for action in ("plan", "prepare", "check", "coordinator", "worker", "local", "evaluate"):
        command = actions.add_parser(action)
        command.add_argument("--config", default="configs/federation.yaml")
        command.add_argument("--mode", choices=list(MODES),
                             help="gpu, gpu_ane, ane, or split (local uses one client from that cohort)")
        command.add_argument("--data", default="data/wikitext-2-raw-v1")
        command.add_argument("--data-size", help=DATA_SIZE_HELP)
        command.add_argument(
            "--heterogeneous", action="store_true",
            help="FedNova + shards ∝ K: gpu 96/80/32 or split GPU-extra/ANE-32 (config heterogeneous:)",
        )
        if action in {"plan", "check"}:
            command.add_argument("--output")
        if action == "check":
            command.add_argument(
                "--server", nargs="?", const=os.environ.get(FEDERATION_SERVER_ENV), default=None,
                help=f"optional TCP check (pass --server to use {FEDERATION_SERVER_ENV}, or HOST:PORT)",
            )
            command.add_argument("--client")
            command.add_argument("--execute", action="store_true", help="real model forward/backward preflight")
        if action in {"coordinator", "worker", "local"}:
            command.add_argument("--tracking-uri", default=os.environ.get("MACREDUCE_TRACKING_URI"),
                                 help="MLflow server, e.g. http://m4-air:5050 (env MACREDUCE_TRACKING_URI)")
        if action in {"local", "evaluate"}:
            command.add_argument(
                "--client",
                help="identity in this mode (default: the coordinator Mac's only client; "
                     "split needs m4-air-gpu or m4-air-ane)",
            )
        if action == "local":
            command.add_argument(
                "--control", choices=list(CONTROLS), default="equal-steps",
                help="equal-steps: union, federated round count; equal-tokens: union, "
                     "rounds * clients; one-shard: this client's IID shard, equal-steps",
            )
            command.add_argument("--output", required=True)
            command.add_argument("--resume", action="store_true")
        if action == "evaluate":
            command.add_argument("--output", required=True)
            command.add_argument(
                "--replace", action="store_true",
                help="drop evaluations.jsonl and re-score every due snapshot on this mode's device",
            )
        if action == "coordinator":
            command.add_argument("--host", default="tailscale", help="tailscale, Tailscale IPv4, or loopback")
            command.add_argument("--port", type=int, default=8765)
            command.add_argument("--output", required=True)
            command.add_argument("--resume", action="store_true")
        if action == "worker":
            command.add_argument("--server", default=os.environ.get(FEDERATION_SERVER_ENV),
                                 help=f"Tailscale HOST:PORT (env {FEDERATION_SERVER_ENV}; CLI overrides)")
            command.add_argument("--client", required=True)
            command.add_argument("--output", required=True)
            command.add_argument(
                "--reconnect-seconds", type=int, default=LATER_PHASE_RECONNECT_S,
                help="wait for the coordinator after this worker is ready (default 900; start workers first)",
            )
    figures = actions.add_parser("figures", help="redraw energy/memory/latency/ANE figures from a worker dir")
    figures.add_argument("directory", help="worker or packed-local directory that has system.jsonl")
    server = actions.add_parser("tracking-server", help="MLflow server for all three Macs")
    server.add_argument("--host", default="tailscale", help="tailscale, Tailscale IPv4, or loopback")
    server.add_argument("--port", type=int, default=5050, help="5000 is taken by the macOS AirPlay Receiver")
    server.add_argument("--store", default="runs/mlflow", help="sqlite metadata + artifact directory")


def _records(args, plan):
    from .lora_client import load_curve_records

    directory = Path(args.data)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("revision") != plan["dataset_revision"]:
        raise ValueError("local dataset revision differs; run federation prepare")
    return load_curve_records(directory, plan["train_examples"])


def _backend(plan, name, records):
    from .backend import ResidentLoraClient

    backend = ResidentLoraClient(plan, client_spec(plan, name), records)
    backend.setup()
    return backend


def _release():
    gc.collect()
    import mlx.core as mx

    mx.clear_cache()


def _address(value):
    if "://" in value or value.count(":") != 1:
        raise ValueError("server must be a Tailscale hostname/IPv4 and port, e.g. m4-air:8765")
    host, port = value.rsplit(":", 1)
    if not host or not 1 <= int(port) <= 65535:
        raise ValueError("invalid server address")
    # Plain gRPC is restricted to the encrypted tailnet or a loopback SSH tunnel.
    try:
        resolved = socket.getaddrinfo(host, int(port), family=socket.AF_INET, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        msg = (f"cannot resolve {host!r}; use the Air's Tailscale IPv4 from `tailscale ip -4` "
               f"on the Air, or MagicDNS from `tailscale status`")
        raise ValueError(msg) from exc
    for result in resolved:
        bind_address(result[4][0])
    return host, int(port)


def phase_directory(output: str, plan: dict) -> Path:
    return Path(output) / f"data-{plan['data_size']}"


def _tracking_server(args):
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    if importlib.util.find_spec("mlflow.server") is None or importlib.util.find_spec("sqlalchemy") is None:
        raise RuntimeError("the MLflow server needs the full package: uv sync --extra tracking-server")
    host = bind_address(args.host)
    if not 1 <= args.port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    store = Path(args.store).resolve()
    store.mkdir(parents=True, exist_ok=True)
    names = {host, "127.0.0.1", "localhost"}
    tailscale = shutil.which("tailscale")
    if tailscale is not None and host != "127.0.0.1":
        status = subprocess.run([tailscale, "status", "--json"], capture_output=True,  # noqa: S603
                                text=True, timeout=5, check=False)
        if status.returncode == 0:
            own = json.loads(status.stdout).get("Self") or {}
            for name in (own.get("DNSName"), own.get("HostName")):
                if name:
                    names.add(name.rstrip("."))
                    names.add(name.rstrip(".").split(".")[0])
    allowed = ",".join(sorted(f"{name}:{args.port}" for name in names))
    command = [sys.executable, "-m", "mlflow", "server", "--host", host, "--port", str(args.port),
               "--backend-store-uri", f"sqlite:///{store / 'mlflow.db'}",
               "--artifacts-destination", str(store / "artifacts"), "--serve-artifacts",
               "--allowed-hosts", allowed]
    print(f"MLflow server on http://{host}:{args.port} (tailnet only); store {store}", flush=True)
    print(f"workers and coordinator: --tracking-uri http://{host}:{args.port}", flush=True)
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    return subprocess.run(command, check=False).returncode  # noqa: S603


def _coordinator(args, plan, records, secret, pending):
    from .backend import ResidentLoraClient
    from .evaluate import Evaluator
    from .flower import serve
    from .state import RunState

    host = bind_address(args.host)
    if not 1 <= args.port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    output = phase_directory(args.output, plan)
    resume = args.resume and (output / "state.json").exists()
    initial = None
    ks = ", ".join(f"{row['id']}={row.get('local_steps', plan['local_steps'])}"
                   for row in plan["clients"])
    print(f"=== data {plan['data_size']}: {plan['train_examples']} lines, {plan['rounds']} rounds, "
          f"aggregate={plan.get('aggregate', 'fedavg')} shard={plan.get('shard', 'equal')} "
          f"K[{ks}] -> {output}", flush=True)
    if not resume:
        print("bootstrapping initial adapter on GPU (once; coordinator then stays on CPU)...",
              flush=True)
        spec = {**plan["clients"][0], "device": "gpu", "grad_checkpoint": False}
        bootstrap = ResidentLoraClient(plan, spec, records)
        initial = bootstrap.setup()
        del bootstrap
        _release()
        print("released bootstrap model", flush=True)
    else:
        print(f"resuming coordinator from {output}", flush=True)
    state = RunState(output, plan, data_identity(records), initial, resume=resume)
    print(f"run_id={state.meta['run_id']} committed={state.version}/{plan['rounds']}", flush=True)
    tracker = None
    if args.tracking_uri:
        from .tracking import Tracker

        tracker = Tracker(args.tracking_uri, state.meta["run_id"], "coordinator", plan)
    tracking = None if tracker is None else (args.tracking_uri, tracker.run_id)
    evaluator = Evaluator(output, plan, Path(args.data), tracking=tracking)
    if state.version == plan["rounds"]:
        print(f"data {plan['data_size']} already committed; only pending evaluations run", flush=True)
        evaluator.start()
        evaluator.resubmit(state.version)
    else:
        serve(state, f"{host}:{args.port}", secret, evaluator, tracker, wait=False)
    pending.append((state, evaluator, tracker))
    return {"data_size": plan["data_size"], "run_id": state.meta["run_id"],
            "committed_version": state.version, "output": str(output)}


def _worker(args, plan, records, secret, later):
    from .flower import PersistentClient, connect

    output = phase_directory(args.output, plan)
    meta_path = output / "worker.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("prepared_version") == plan["rounds"] - 1:
            print(f"=== data {plan['data_size']}: this worker already prepared the final round; "
                  f"skipping. If the coordinator still needs it, rerun with --data-size "
                  f"{plan['data_size']}", flush=True)
            return {"data_size": plan["data_size"], "skipped": "final round already prepared"}
    print(f"=== data {plan['data_size']}: loading {args.client} (model + LoRA); "
          "first load can take a minute...", flush=True)
    backend = _backend(plan, args.client, records)
    print(f"ready placement={backend.placement()}", flush=True)
    print(f"{args.client}: model loaded; waiting for coordinator at {args.server} "
          f"(start the coordinator after all workers print ready)", flush=True)
    client = PersistentClient(backend, plan, args.client, data_identity(records), output, secret)
    client.tracking_uri = args.tracking_uri
    budget = max(args.reconnect_seconds, LATER_PHASE_RECONNECT_S) if later else args.reconnect_seconds
    try:
        connect(client, args.server, reconnect_seconds=budget)
    except BaseException:
        client.close_tracking("FAILED")
        raise
    client.close_tracking()
    del client, backend
    _release()
    return {"data_size": plan["data_size"], "client": args.client, "checkpoint": str(output)}


def execute(args, get_token):
    action = args.federation_action
    if action == "tracking-server":
        return _tracking_server(args)
    if action == "figures":
        from macreduce.observe.plots import write_federation_figures

        written = write_federation_figures(Path(args.directory))
        print("\n".join(str(path) for path in written) or "no figures (need system.jsonl or steps.jsonl)")
        return None
    sizes = data_sizes(Path(args.config), args.data_size)
    plans = [load_plan(Path(args.config), args.mode, size,
                       heterogeneous=getattr(args, "heterogeneous", False))
             for size in sizes]
    results = []
    if action == "local":
        from .local import local_client_id, run_centralized

        for plan in plans:
            spec = client_spec(plan, local_client_id(plan, args.client))
            output = phase_directory(args.output, plan)
            results.append(run_centralized(
                output, plan, spec, _records(args, plan), Path(args.data),
                resume=args.resume, tracking_uri=args.tracking_uri,
                control=args.control))
        result = {"phases": results, "scope": results[0]["scope"]}
    elif action == "evaluate":
        from .evaluate import score_committed
        from .local import configure_control, local_client_id

        for plan in plans:
            spec = client_spec(plan, local_client_id(plan, args.client))
            output = phase_directory(args.output, plan)
            if not (output / "state.json").exists():
                msg = f"no state.json in {output}; wait for the trainer to commit"
                raise ValueError(msg)
            meta = json.loads((output / "state.json").read_text())
            configured = meta.get("plan") or configure_control(
                plan, (meta.get("receipts") or {}).get("0", {}).get("control") or "equal-steps")
            results.append(score_committed(
                output, configured, Path(args.data), spec, replace=args.replace))
        result = {"phases": results, "scope": "packed-local eval on the training placement"}
    elif action in {"coordinator", "worker"}:
        secret = get_token()
        # Keep optional upstream analytics off the critical training/network path.
        os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")
        if importlib.util.find_spec("flwr") is None:
            raise RuntimeError("install the federation extra: uv sync --extra federation")
        if action == "worker":
            if not args.server:
                msg = f"worker requires --server HOST:PORT or {FEDERATION_SERVER_ENV} in .env"
                raise ValueError(msg)
            _address(args.server)
            if not 1 <= args.reconnect_seconds <= 86400:
                raise ValueError("reconnect-seconds must be between 1 and 86400")
        from .flower import finish

        pending = []
        try:
            for index, plan in enumerate(plans):
                records = _records(args, plan)
                if action == "coordinator":
                    results.append(_coordinator(args, plan, records, secret, pending))
                else:
                    results.append(_worker(args, plan, records, secret, later=index > 0))
            for state, evaluator, tracker in pending:
                finish(state, evaluator, tracker)
        except BaseException:
            for _, evaluator, tracker in pending:
                evaluator.terminate()
                if tracker is not None:
                    tracker.close("FAILED")
            raise
        result = {"phases": results, "scope": plans[0]["scope"]}
    else:
        for plan in plans:
            if action == "plan":
                results.append({**plan, "backend_support": {
                    "gpu": "implemented; each device requires execution preflight",
                    "gpu_ane": "last decoder block on the Neural Engine, chip-native weight "
                               "compression; each device requires execution preflight",
                    "ane": "every decoder block on the Neural Engine, head/loss/AdamW on the GPU; "
                           "each device requires execution preflight",
                    "split": "gpu and/or ane per Mac (split.devices; default M1 GPU-only)",
                }})
            elif action == "prepare":
                from macreduce.train.finetune import prepare_dataset

                prepare_dataset(Path(args.data))
                results.append({"data_size": plan["data_size"],
                                "data_sha256": data_identity(_records(args, plan)),
                                "train_examples": plan["train_examples"]})
            else:
                row = {"plan": plan, "network": "not checked", "backend": "not executed"}
                if args.server:
                    host, port = _address(args.server)
                    try:
                        with socket.create_connection((host, port), timeout=5):
                            row["network"] = "TCP reachable; authenticated identity checked when worker joins"
                    except OSError as exc:
                        msg = (f"{host}:{port} refused the connection; start the coordinator first, "
                               "or omit --server for a local GPU preflight")
                        raise OSError(msg) from exc
                if args.execute:
                    if not args.client:
                        raise ValueError("--execute preflight requires --client")
                    backend = _backend(plan, args.client, _records(args, plan))
                    row["backend"] = {"forward_backward_preflight": "passed",
                                      "placement": backend.placement()}
                    del backend
                    _release()
                results.append(row)
        result = results[0] if len(results) == 1 else results
    text = json.dumps(result, indent=2, allow_nan=False)
    if action in {"plan", "check"} and args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n")
    print(text)
    return None
