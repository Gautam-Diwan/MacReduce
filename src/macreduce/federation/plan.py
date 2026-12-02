"""Explicit, hashable remote-federation plans. No hardware imports or secrets."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import yaml

from macreduce.ane.policy import ANE_COMPRESS
from macreduce.serve.serving import MODEL_REVISIONS
from macreduce.train.finetune import DATASET_REVISION, DEFAULT_RECIPE, TRAIN_MODEL, validate_recipe

from .wire import CODECS

# gpu_ane: the last decoder block on the Neural Engine. ane: every decoder block on the Neural
# Engine, with embedding, head, loss and AdamW on the GPU. split: gpu and/or ane per Mac
# (machines.<id>.split.devices; default both).
MODES = {"gpu": ("gpu",), "gpu_ane": ("gpu_ane",), "ane": ("ane",), "split": ("gpu", "ane")}
COMPUTE_DTYPES = ("float32", "float16", "bfloat16")


def split_devices(mode: str, settings: dict) -> tuple[str, ...]:
    """Which logical clients this machine starts in ``mode``. Default is every device in MODES."""
    allowed = MODES[mode]
    extra = settings.get("split") if mode == "split" else None
    if not isinstance(extra, dict) or extra.get("devices") is None:
        return allowed
    devices = extra["devices"]
    if not isinstance(devices, list) or not devices:
        raise ValueError("split.devices must be a non-empty list of gpu and/or ane")
    if any(device not in allowed for device in devices):
        raise ValueError("split.devices may only list gpu and ane")
    if len(set(devices)) != len(devices):
        raise ValueError("split.devices must not repeat a device")
    return tuple(devices)


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def implementation_hash() -> str:
    root = Path(__file__).parent
    digest = hashlib.sha256()
    files = sorted(path for path in root.glob("*.py") if path.name != "__init__.py")
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def positive(value, name, maximum=1_000_000):
    if type(value) is not int or not 1 <= value <= maximum:
        msg = f"{name} must be an integer in [1, {maximum}]"
        raise ValueError(msg)
    return value


def data_sizes(path: Path, choice: str | None = None) -> list[str]:
    """The data presets a command runs, in order. ``both`` means every preset, smallest first."""
    body = yaml.safe_load(path.read_text())
    presets = (body.get("data") or {}).get("presets")
    if not isinstance(presets, dict) or not presets or not all(
            isinstance(name, str) and isinstance(row, dict) and "train_examples" in row
            for name, row in presets.items()):
        raise ValueError("data.presets maps quoted names to mappings with train_examples")
    names = sorted(presets, key=lambda name: presets[name]["train_examples"])
    if choice in (None, ""):
        return names[:1]
    if choice == "both":
        return names
    if choice not in names:
        msg = f"data size must be one of {names} or both"
        raise ValueError(msg)
    return [choice]


def load_plan(path: Path, mode: str | None = None, data_size: str | None = None) -> dict:
    body = yaml.safe_load(path.read_text())
    if not isinstance(body, dict) or body.get("schema") != 1:
        raise ValueError("federation config requires schema: 1")
    (data_size,) = data_sizes(path, data_size)
    preset = body["data"]["presets"][data_size]
    if not isinstance(preset, dict) or set(preset) != {"train_examples", "rounds", "eval_every_rounds"}:
        raise ValueError("each data preset needs train_examples, rounds and eval_every_rounds")
    mode = mode or body.get("mode", "gpu")
    if mode not in MODES:
        raise ValueError("mode must be gpu, gpu_ane, ane, or split")
    machines = body.get("machines")
    if not isinstance(machines, dict) or not 1 <= len(machines) <= 8:
        raise ValueError("configure between one and eight named machines")
    coordinator = body.get("coordinator")
    if not isinstance(coordinator, str) or coordinator not in machines:
        raise ValueError("coordinator must name one of the configured machines")
    clients = []
    for machine, settings in machines.items():
        if not isinstance(machine, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", machine):
            raise ValueError("machine IDs must be short lowercase names with hyphens")
        if not isinstance(settings, dict):
            raise ValueError("machine settings must be a mapping")
        for device in split_devices(mode, settings):
            local = {**settings, **settings.get(device, {})}
            if mode == "split" and isinstance(settings.get("split"), dict):
                extra = settings["split"].get(device)
                if isinstance(extra, dict):
                    local = {**local, **extra}
            checkpoint = local.get("grad_checkpoint", False)
            if type(checkpoint) is not bool:
                raise ValueError("grad_checkpoint must be true or false; calibration is a TODO")
            weight = local.get("weight", 1.0)
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise ValueError("objective weight must be numeric")
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError("objective weight must be finite and positive")
            compute_dtype = local.get("compute_dtype", "float32")
            if compute_dtype not in COMPUTE_DTYPES:
                msg = f"compute_dtype must be one of {COMPUTE_DTYPES}"
                raise ValueError(msg)
            if device in {"gpu_ane", "ane"} and compute_dtype != "float16":
                msg = (f"{device} requires compute_dtype float16; the ANE dataplane is fp16 "
                       "(no fp32/bf16 compute)")
                raise ValueError(msg)
            ane_compress = local.get("ane_compress")
            if device in {"gpu_ane", "ane"}:
                if ane_compress is None:
                    ane_compress = "auto"
                if ane_compress not in ANE_COMPRESS:
                    msg = f"ane_compress must be one of {ANE_COMPRESS}"
                    raise ValueError(msg)
            elif ane_compress is not None:
                raise ValueError("ane_compress applies only to gpu_ane and ane clients")
            compile_step = local.get("compile_step", True)
            if type(compile_step) is not bool:
                raise ValueError("compile_step must be true or false")
            clients.append({
                "id": f"{machine}-{device}", "machine": machine, "device": device,
                "microbatch": positive(local.get("microbatch", 1), "microbatch", 64),
                "accumulation": positive(local.get("accumulation", 1), "accumulation", 64),
                "grad_checkpoint": checkpoint, "weight": float(weight),
                "compute_dtype": compute_dtype, "compile_step": compile_step,
                "ane_compress": ane_compress,
            })
    if not clients:
        raise ValueError("mode produced no clients")
    total = sum(row["weight"] for row in clients)
    for row in clients:
        row["weight"] /= total
    training = body.get("training", {})
    recipe = validate_recipe({**DEFAULT_RECIPE, **body.get("recipe", {})})
    if recipe["dropout"] != 0:
        raise ValueError("remote deterministic recovery currently requires LoRA dropout 0")
    lr = training.get("learning_rate", 1e-4)
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("learning rate must be finite and positive")
    deadline = training.get("round_timeout", 1800)
    positive(deadline, "round_timeout", 86400)
    seed = training.get("seed", 1)
    if type(seed) is not int or not 0 <= seed <= 1_000_000:
        raise ValueError("seed must be a nonnegative integer")
    sequence = positive(training.get("max_seq_length", 512), "sequence", 4096)
    if sequence < 2:
        raise ValueError("sequence must be at least two tokens")
    codec = training.get("wire", "fp32")
    if codec not in CODECS:
        msg = f"wire must be one of {CODECS}"
        raise ValueError(msg)
    packed = training.get("pack_sequences", False)
    if type(packed) is not bool:
        raise ValueError("pack_sequences must be true or false")
    keep = training.get("keep_generations", 2)
    if type(keep) is not int or keep < 1:
        raise ValueError("keep_generations must be a positive integer")
    rounds = positive(preset["rounds"], "rounds", 100000)
    local_steps = positive(training.get("local_steps", 2), "local_steps", 10000)
    warmup = 0 if recipe["lr_schedule"] is None else int(recipe["lr_schedule"].get("warmup", 0))
    if warmup >= rounds * local_steps:
        msg = f"warmup {warmup} must be shorter than {rounds * local_steps} local steps"
        raise ValueError(msg)
    evaluation = body.get("evaluation") or {}
    if not isinstance(evaluation, dict) or set(evaluation) - {"val_batches"}:
        raise ValueError("evaluation takes val_batches; the cadence is per data preset")
    evaluation = {
        "every_rounds": positive(preset["eval_every_rounds"], "eval_every_rounds", rounds),
        "val_batches": positive(evaluation.get("val_batches", 40), "val_batches", 100000),
    }
    return {
        "schema": 1, "mode": mode, "coordinator": coordinator, "clients": clients,
        "implementation_sha256": implementation_hash(),
        "model": TRAIN_MODEL, "model_revision": MODEL_REVISIONS[TRAIN_MODEL],
        "dataset_revision": DATASET_REVISION,
        "data_size": data_size,
        "train_examples": positive(preset["train_examples"], "train_examples", 100000),
        "seed": seed,
        "max_seq_length": sequence,
        "rounds": rounds, "local_steps": local_steps,
        "wire": codec, "pack_sequences": packed, "keep_generations": keep,
        "learning_rate": float(lr), "round_timeout": deadline, "recipe": recipe,
        "evaluation": evaluation,
        "scope": "explicit fixed-round pilot; hardware batch/sync calibration is TODO",
    }


def client_spec(plan: dict, name: str) -> dict:
    for row in plan["clients"]:
        if row["id"] == name:
            return row
    msg = f"client {name!r} is not in this {plan['mode']} cohort"
    raise ValueError(msg)


def data_identity(records: list[dict]) -> str:
    return fingerprint([row["text"] for row in records])


def shard_indices(plan: dict, name: str, size: int) -> list[int]:
    """Disjoint seeded IID shards; weights are explicit, not inferred from speed."""
    import numpy as np

    names = [row["id"] for row in plan["clients"]]
    if size < len(names):
        raise ValueError("the training prefix needs at least one record per client")
    rank = names.index(name)
    order = np.random.default_rng(plan["seed"]).permutation(size)
    return [int(index) for index in order[rank::len(names)]]


def bind_address(value: str) -> str:
    if value == "tailscale":
        tailscale = shutil.which("tailscale")
        if tailscale is None:
            raise ValueError("tailscale is not on PATH")
        result = subprocess.run(  # noqa: S603
            [tailscale, "ip", "-4"], capture_output=True, text=True, timeout=10, check=True
        )
        value = result.stdout.strip().splitlines()[0]
    address = ipaddress.ip_address(value)
    if address.version != 4 or not (address.is_loopback or address in ipaddress.ip_network(
        "100.64.0.0/10"
    )):
        raise ValueError("bind to loopback or the Mac's Tailscale IPv4; wildcard/public binds refused")
    return str(address)


def summarize_tailscale(status: dict) -> dict:
    """Classify peer paths from `tailscale status --json`. Addresses are dropped."""
    self = status.get("Self") or {}
    peers = []
    for peer in (status.get("Peer") or {}).values():
        if not isinstance(peer, dict):
            continue
        cur = peer.get("CurAddr") or ""
        relay = peer.get("Relay") or ""
        peer_relay = peer.get("PeerRelay") or ""
        if not peer.get("Online"):
            kind = "offline"
        elif cur:
            kind = "direct"
        elif peer_relay:
            kind = "peer-relay"
        elif peer.get("Active"):
            kind = "derp"
        else:
            kind = "idle"
        host = peer.get("HostName") or peer.get("DNSName") or "unknown"
        peers.append({
            "host": str(host).rstrip("."),
            "online": bool(peer.get("Online")),
            "active": bool(peer.get("Active")),
            "path": kind,
            "relay": relay or None,
            "rx_bytes": peer.get("RxBytes"),
            "tx_bytes": peer.get("TxBytes"),
        })
    host = self.get("HostName") or self.get("DNSName")
    return {
        "available": True,
        "self": str(host).rstrip(".") if host else None,
        "backend_state": status.get("BackendState"),
        "peers": sorted(peers, key=lambda row: row["host"]),
    }


def format_tailscale(snapshot: dict) -> str:
    if not snapshot.get("available"):
        return f"tailscale unavailable ({snapshot.get('reason', 'unknown')})"
    host = snapshot.get("self") or "self"
    peers = snapshot.get("peers") or []
    if not peers:
        return f"tailscale {host}: no peers"
    parts = []
    for row in peers:
        extra = f"/{row['relay']}" if row["path"] == "derp" and row.get("relay") else ""
        parts.append(f"{row['host']}:{row['path']}{extra}")
    return f"tailscale {host} " + " ".join(parts)


def capture_tailscale() -> dict:
    binary = shutil.which("tailscale")
    if binary is None:
        return {"available": False, "reason": "tailscale not on PATH"}
    try:
        result = subprocess.run(  # noqa: S603
            [binary, "status", "--json"], capture_output=True, text=True, timeout=5, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "reason": str(exc)}
    if result.returncode != 0:
        err = (result.stderr or result.stdout).strip() or f"exit {result.returncode}"
        return {"available": False, "reason": err[:200]}
    try:
        body = json.loads(result.stdout)
    except json.JSONDecodeError:
        return {"available": False, "reason": "status --json was not JSON"}
    if not isinstance(body, dict):
        return {"available": False, "reason": "status --json was not an object"}
    return summarize_tailscale(body)
