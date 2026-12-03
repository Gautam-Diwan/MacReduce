"""Packed single-Mac control: same recipe as federation, no FedAvg."""

from __future__ import annotations

import json
import time
from pathlib import Path

from .plan import client_spec, data_identity
from .state import RunState

CONTROLS = ("equal-steps", "equal-tokens", "one-shard")


def configure_control(plan: dict, control: str) -> dict:
    """
    Select data partition and step budget. Does not train.

    equal-steps: union of the prefix, same round count as the federated preset.
    equal-tokens: union, rounds times the client count. one-shard: that client's
    federated IID shard at the equal-steps budget.
    """
    if control not in CONTROLS:
        msg = f"control must be one of {CONTROLS}"
        raise ValueError(msg)
    configured = dict(plan)
    n_clients = len(plan["clients"])
    if n_clients < 1:
        raise ValueError("control needs a non-empty client list")
    factor = n_clients if control == "equal-tokens" else 1
    configured["rounds"] = plan["rounds"] * factor
    configured["control"] = control
    configured["partition"] = "federated" if control == "one-shard" else "full"
    warmup = 0 if plan["recipe"]["lr_schedule"] is None else int(
        plan["recipe"]["lr_schedule"].get("warmup", 0))
    steps = configured["rounds"] * plan["local_steps"]
    original = plan["rounds"] * plan["local_steps"]
    if warmup < original and warmup >= steps:
        msg = f"warmup {warmup} must be shorter than {steps} local steps"
        raise ValueError(msg)
    return configured


def local_client_id(plan: dict, client: str | None) -> str:
    """Coordinator Mac identity in ``plan``. Split has two; pass ``--client`` explicitly."""
    if client:
        return client_spec(plan, client)["id"]
    coordinator = plan["coordinator"]
    matches = [row["id"] for row in plan["clients"] if row["machine"] == coordinator]
    if len(matches) == 1:
        return matches[0]
    msg = (f"{plan['mode']} has {len(matches)} clients on {coordinator}; "
           "pass --client, e.g. m4-air-gpu or m4-air-ane")
    raise ValueError(msg)


def append_round(root: Path, row: dict) -> None:
    path = Path(root) / "rounds.jsonl"
    with path.open("a") as handle:
        handle.write(json.dumps(row, allow_nan=False) + "\n")


def run_centralized(output: Path, plan: dict, spec: dict, records: list[dict], data_dir: Path,
                    *, resume: bool, tracking_uri: str | None, control: str = "equal-steps") -> dict:
    from .backend import ResidentLoraClient
    from .evaluate import EvalSession, due, publish_evaluations, score_due

    plan = configure_control(plan, control)
    partition = plan["partition"]
    root = Path(output)
    print(f"=== centralized packed control {control} data {plan['data_size']}: "
          f"{len(records)} prefix lines, {plan['rounds']} x {plan['local_steps']} steps, "
          f"partition={partition}, no FedAvg -> {root}",
          flush=True)
    backend = ResidentLoraClient(plan, spec, records, partition=partition)
    print(f"loading {spec['id']} (model + LoRA); packing {len(backend.records)} lines...",
          flush=True)
    initial = backend.setup()
    packed = 0 if backend.packed is None else len(backend.packed)
    print(f"ready placement={backend.placement()} packed_rows={packed} "
          f"train_lines={len(backend.records)}", flush=True)
    data_hash = data_identity(records)
    trainer = root / "trainer"
    if resume and (root / "state.json").exists():
        state = RunState(root, plan, data_hash, resume=True)
        if not (trainer / "trainer.json").exists():
            raise ValueError("resume needs trainer/ from this centralized run")
        backend.restore(trainer)
        print(f"resuming version {state.version}/{plan['rounds']} "
              f"cursor={backend.cursor} updates={backend.updates}", flush=True)
    else:
        state = RunState(root, plan, data_hash, initial)
        backend.save(trainer)
    tracker = None
    if tracking_uri:
        from .tracking import Tracker

        tracker = Tracker(tracking_uri, state.meta["run_id"], "centralized", plan, client=spec["id"])
        tracker.tags({"macreduce.kind": "centralized", "macreduce.control": control,
                      "macreduce.partition": partition})
    from .tracking import SystemSampler

    sampler = SystemSampler(root, tracker, machine=spec["machine"]).start()
    tracking = None if tracker is None else (tracking_uri, tracker.run_id)
    session = EvalSession(root=root, plan=plan, data_dir=data_dir, tracking=tracking, spec=spec)
    prepared = False

    def score_version(version: int, adapter: dict | None) -> None:
        nonlocal prepared
        if not due(plan, version):
            return
        if not prepared:
            session.prepare(backend.tokenizer)
            prepared = True
        backend.model.eval()
        try:
            score_due(session, version, backend.model, adapter)
        finally:
            backend.model.train()

    if state.version == 0:
        score_version(0, state.adapter)
    try:
        while state.version < plan["rounds"]:
            started = time.perf_counter()
            after, stats = backend.train_round(None)
            receipt = {
                "kind": "centralized", "control": control, "partition": partition,
                "id": spec["id"],
                **{key: stats[key] for key in (
                    "tokens", "loss", "optimizer_updates", "cursor", "compute_s",
                    "peak_memory_bytes", "pack_sequences") if key in stats},
                "wall_s": time.perf_counter() - started,
            }
            state.advance(after, receipt)
            backend.save(trainer)
            row = {"version": state.version, **receipt}
            append_round(root, row)
            print(f"version {state.version}/{plan['rounds']} loss={stats['loss']:.4f} "
                  f"tokens={stats['tokens']} compute={stats['compute_s']:.1f}s "
                  f"updates={stats['optimizer_updates']}", flush=True)
            if tracker is not None:
                tracker.metrics({
                    "round/loss": stats["loss"], "round/tokens": float(stats["tokens"]),
                    "round/compute_s": stats["compute_s"],
                    "round/peak_memory_bytes": float(stats["peak_memory_bytes"]),
                }, state.version)
                if backend.last_steps:
                    tracker.series([
                        ("train/loss", step["loss"], step["update"], step["t"])
                        for step in backend.last_steps
                    ])
            score_version(state.version, after)
            if tracker is not None:
                publish_evaluations(tracker, root)
        print(f"evaluations written to {root / 'evaluations.jsonl'} "
              f"(device={spec['device']})", flush=True)
        if tracker is not None:
            publish_evaluations(tracker, root)
        summary = sampler.stop()
        (root / "system-summary.json").write_text(json.dumps(summary) + "\n")
        from macreduce.observe.plots import write_federation_figures

        write_federation_figures(root)
        if tracker is not None:
            for name in ("rounds.jsonl", "evaluations.jsonl", "state.json",
                         "system-summary.json", "system.jsonl"):
                tracker.artifact(root / name)
            tracker.close("FINISHED")
    except BaseException:
        sampler.stop()
        if tracker is not None:
            tracker.close("FAILED")
        raise
    return {
        "kind": "centralized", "control": control, "partition": partition,
        "data_size": plan["data_size"],
        "run_id": state.meta["run_id"], "committed_version": state.version,
        "rounds": plan["rounds"], "local_steps": plan["local_steps"],
        "packed_rows": packed, "train_lines": len(backend.records), "output": str(root),
        "scope": "packed single-Mac control; no Flower, no FedAvg, no int8 wire",
        "client": spec["id"], "device": spec["device"],
    }
