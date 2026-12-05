"""Real Flower loopback transport with an injected CPU numerical client.

These tests never impersonate GPU/ANE execution. Physical networks and MLX
are validated separately; the mode parametrization tests cohort orchestration.
"""

import functools
import importlib.util
import io
import json
import math
import operator
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from macreduce.federation.backend import (
    ResidentLoraClient,
    collate,
    mlx_to_numpy,
    packed_rows,
    sample_indices,
)
from macreduce.federation.evaluate import (
    Evaluator,
    due,
    eval_client_spec,
    publish_evaluations,
    recorded,
)
from macreduce.federation.local import configure_control, local_client_id
from macreduce.federation.plan import (
    bind_address,
    data_sizes,
    fingerprint,
    format_tailscale,
    load_plan,
    local_steps_for,
    shard_counts,
    shard_indices,
    summarize_tailscale,
)
from macreduce.federation.state import RunState, pack_adapter, unpack_adapter
from macreduce.train.finetune import DEFAULT_RECIPE

flwr = pytest.importorskip("flwr", reason="install the federation extra to test Flower transport")
from flwr.common import FitIns, GetPropertiesIns, Parameters, ndarrays_to_parameters  # noqa: E402

from macreduce.federation.flower import (  # noqa: E402
    FixedCohort,
    PersistentClient,
    client_session,
    decode_parameters,
    serve,
    signed,
    verified,
)
from macreduce.federation.wire import encode, layout  # noqa: E402

SECRET = "a-test-secret-with-at-least-24-characters"
DATA_HASH = fingerprint(["fixed test corpus"])


@pytest.fixture(autouse=True)
def no_upstream_analytics(monkeypatch):
    from flwr.supercore import telemetry

    monkeypatch.setattr(telemetry, "FLWR_TELEMETRY_ENABLED", "0")


def plan(mode="gpu", rounds=2, wire="fp32"):
    result = load_plan(Path("configs/federation.yaml"), mode)
    result.update(rounds=rounds, local_steps=2, round_timeout=10, wire=wire,
                  pack_sequences=False, keep_generations=2)
    return result


class NumericalClient:
    """Durable deterministic SGD oracle, injected only by tests."""

    def __init__(self, increment):
        self.value = np.zeros(2, np.float32)
        self.increment = increment
        self.cursor = 0
        self.calls = 0

    def snapshot(self):
        return {"adapter": self.value.copy()}

    def train_round(self, start, steps=None, learning_rate=None):
        self.calls += 1
        count = 2 if steps is None else steps
        self.cursor += count
        self.value = start["adapter"] + count * self.increment
        return self.snapshot(), {
            "tokens": 2 * count, "cursor": self.cursor, "loss": 1.0,
            "peak_memory_bytes": 1_000_000 * self.increment,
        }

    def save(self, path):
        path.mkdir(parents=True, exist_ok=True)
        (path / "oracle.json").write_text(json.dumps({"cursor": self.cursor,
                                                      "value": self.value.tolist()}))

    def restore(self, path):
        data = json.loads((path / "oracle.json").read_text())
        self.cursor = data["cursor"]
        self.value = np.array(data["value"], np.float32)


def clients_for(tmp_path, configuration):
    return [PersistentClient(NumericalClient(i + 1), configuration, spec["id"], DATA_HASH,
                             tmp_path / spec["id"], SECRET)
            for i, spec in enumerate(configuration["clients"])]


def jobs_for(state, clients):
    strategy = FixedCohort(state, SECRET)
    proxies = {str(i): SimpleNamespace(
        cid=str(i), get_properties=lambda ins, timeout, group_id, c=client: c.get_properties(ins)
    ) for i, client in enumerate(clients)}
    manager = SimpleNamespace(wait_for=lambda *args, **kwargs: True, all=lambda: proxies)
    encoded = encode(state.adapter, state.plan["wire"])
    form = layout(state.meta["schema"], state.plan["wire"])
    payload = ndarrays_to_parameters([encoded[name] for name in form.names])
    return strategy, strategy.configure_fit(1, payload, manager)


def test_join_wait_is_not_counted_as_hello(tmp_path):
    config = plan()
    state = RunState(tmp_path / "server", config, DATA_HASH, {"adapter": np.zeros(2, np.float32)})
    clients = clients_for(tmp_path, config)
    strategy = FixedCohort(state, SECRET)
    proxies = {str(i): SimpleNamespace(
        cid=str(i), get_properties=lambda ins, timeout, group_id, c=client: c.get_properties(ins)
    ) for i, client in enumerate(clients)}

    def wait_for(*_args, **_kwargs):
        time.sleep(0.12)
        return True

    manager = SimpleNamespace(wait_for=wait_for, all=lambda: proxies)
    encoded = encode(state.adapter, state.plan["wire"])
    form = layout(state.meta["schema"], state.plan["wire"])
    payload = ndarrays_to_parameters([encoded[name] for name in form.names])
    strategy.configure_fit(1, payload, manager)
    assert strategy._join_s >= 0.12
    assert strategy._hello_s < strategy._join_s


def test_modes_configurable_batches_and_disjoint_shards():
    for mode, count in [("gpu", 3), ("gpu_ane", 3), ("ane", 3), ("split", 5)]:
        config = plan(mode)
        assert len(config["clients"]) == count
        assert sum(row["weight"] for row in config["clients"]) == pytest.approx(1)
        shards = [shard_indices(config, row["id"], 31) for row in config["clients"]]
        assert sorted(functools.reduce(operator.iadd, shards, [])) == list(range(31))
    assert all(row["grad_checkpoint"] is False for row in plan()["clients"])
    assert all(row["compile_step"] is True for row in plan()["clients"])
    assert plan()["coordinator"] == "m4-air"


def test_data_presets_are_three_epoch_runs_at_32_local_steps():
    path = Path("configs/federation.yaml")
    assert data_sizes(path) == ["4096"]
    assert data_sizes(path, "both") == ["4096", "12288"]
    assert data_sizes(path, "12288") == ["12288"]
    with pytest.raises(ValueError, match="data size must be one of"):
        data_sizes(path, "8192")
    small, large = (load_plan(path, data_size=size) for size in ("4096", "12288"))
    assert small["local_steps"] == large["local_steps"] == 32
    assert small["rounds"] * 32 == 800 and small["train_examples"] == 4096
    assert large["rounds"] * 32 == 2560 and large["train_examples"] == 12288
    assert small["evaluation"] == {"every_rounds": 5, "val_batches": 40}
    assert large["evaluation"] == {"every_rounds": 10, "val_batches": 40}
    assert small["recipe"]["lr_schedule"] == DEFAULT_RECIPE["lr_schedule"]
    assert fingerprint(small) != fingerprint(large)
    assert due(small, 0) == [("validation", 40)]
    assert due(small, 7) == []
    assert due(small, 10) == [("validation", 40)]
    assert due(small, 25) == [("validation", 40), ("validation", -1), ("test", -1)]


def test_data_presets_and_evaluation_are_validated(tmp_path):
    path = tmp_path / "federation.yaml"
    text = Path("configs/federation.yaml").read_text()
    path.write_text(text.replace("eval_every_rounds: 5", "eval_every_rounds: 0"))
    with pytest.raises(ValueError, match="eval_every_rounds"):
        load_plan(path)
    path.write_text(text.replace("val_batches: 40", "val_batches: 40\n  every_rounds: 3"))
    with pytest.raises(ValueError, match="evaluation takes val_batches"):
        load_plan(path)
    path.write_text(text.replace('"4096":', "4096:"))
    with pytest.raises(ValueError, match="quoted names"):
        load_plan(path)


def _fake_evaluations(_plan, _data_dir, root, jobs, _tracking, _spec=None):
    with (Path(root) / "evaluations.jsonl").open("a") as log:
        while (job := jobs.get()) is not None:
            for split, batches in job["jobs"]:
                log.write(json.dumps({"version": job["version"], "split": split,
                                      "batches": batches}) + "\n")


def _crash(_plan, _data_dir, _root, _jobs, _tracking, _spec=None):
    raise SystemExit(3)


def test_evaluator_records_due_versions_and_skips_recorded(tmp_path):
    config = plan(rounds=4)
    config["evaluation"] = {"every_rounds": 2, "val_batches": 3}
    adapter = {"adapter": np.zeros(2, np.float32)}
    evaluator = Evaluator(tmp_path, config, tmp_path, target=_fake_evaluations)
    evaluator.start()
    for version in range(5):
        evaluator.submit(version, adapter)
    evaluator.close()
    assert recorded(tmp_path) == {(0, "validation", 3), (2, "validation", 3),
                                  (4, "validation", 3), (4, "validation", -1), (4, "test", -1)}
    resumed = Evaluator(tmp_path, config, tmp_path, target=_fake_evaluations)
    resumed.start()
    assert resumed.resubmit(4) == []
    resumed.close()


def test_publish_evaluations_sends_each_jsonl_row_once(tmp_path):
    (tmp_path / "evaluations.jsonl").write_text(
        json.dumps({"version": 0, "split": "validation", "batches": 40,
                    "loss": 4.12, "perplexity": 61.7, "seconds": 45.9}) + "\n"
        + json.dumps({"version": 25, "split": "test", "batches": -1,
                      "loss": 3.34, "perplexity": 28.17, "seconds": 534}) + "\n"
    )

    class _Sink:
        def __init__(self):
            self.rows = []

        def metrics(self, values, step):
            self.rows.append((step, values))

    sink = _Sink()
    done = publish_evaluations(sink, tmp_path)
    assert len(sink.rows) == 2
    assert sink.rows[0][0] == 0 and sink.rows[0][1]["eval/val_subset_ppl"] == 61.7
    assert sink.rows[1][0] == 25 and sink.rows[1][1]["eval/test_ppl"] == 28.17
    publish_evaluations(sink, tmp_path, done)
    assert len(sink.rows) == 2


def test_eval_client_spec_defaults_to_gpu_and_keeps_engine_spec():
    config = plan("ane")
    gpu = eval_client_spec(config, None)
    assert gpu["device"] == "gpu"
    ane = next(row for row in config["clients"] if row["device"] == "ane")
    assert eval_client_spec(config, ane)["device"] == "ane"


def test_evaluator_spawn_forwards_engine_spec(tmp_path):
    config = plan("ane")
    spec = next(row for row in config["clients"] if row["device"] == "ane")
    evaluator = Evaluator(tmp_path, config, tmp_path, target=_fake_evaluations, spec=spec)
    assert evaluator.process._args[-1]["device"] == "ane"
    evaluator.terminate()


def test_dead_evaluator_is_an_error_not_a_skipped_metric(tmp_path):
    evaluator = Evaluator(tmp_path, plan(), tmp_path, target=_crash)
    evaluator.start()
    evaluator.process.join(timeout=30)
    with pytest.raises(RuntimeError, match="evaluation process exited with code 3"):
        evaluator.submit(0, {"adapter": np.zeros(2, np.float32)})


def test_coordinator_must_name_a_configured_machine(tmp_path):
    path = tmp_path / "federation.yaml"
    path.write_text(Path("configs/federation.yaml").read_text().replace(
        "coordinator: m4-air", "coordinator: missing-host"
    ))
    with pytest.raises(ValueError, match="coordinator must name"):
        load_plan(path)


def test_sampler_continues_without_resetting_at_round_boundaries():
    full = sample_indices(5, 0, 12, 3)
    assert full == sample_indices(5, 0, 4, 3) + sample_indices(5, 4, 8, 3)
    assert len(set(full[:5])) == len(set(full[5:10])) == 5
    tok = SimpleNamespace(encode=lambda text: [2] * len(text), eos_token_id=1)
    batch, lengths = collate([{"text": "abc"}, {"text": "abcdef"}], tok, 5)
    assert batch.shape == (2, 5)
    np.testing.assert_array_equal(lengths, [[0, 4], [0, 5]])
    assert batch[0, 3] == 1
    rows = packed_rows([{"text": "aa"}, {"text": "bbbb"}], tok, 4)
    assert rows[0] == [2, 2, 1, 2, 2]
    assert all(len(row) == 5 for row in rows)


def test_full_partition_keeps_prefix_order_and_advance_skips_fedavg(tmp_path):
    config = plan("gpu")
    spec = config["clients"][0]
    records = [{"text": str(i)} for i in range(12)]
    sharded = ResidentLoraClient(config, spec, records)
    full = ResidentLoraClient(config, spec, records, partition="full")
    assert full.records == records
    assert len(sharded.records) == 4
    with pytest.raises(ValueError, match="federated"):
        ResidentLoraClient(config, spec, records, partition="shard")
    state = RunState(tmp_path / "central", config, DATA_HASH, {"adapter": np.zeros(2, np.float32)})
    state.advance({"adapter": np.ones(2, np.float32)}, {"kind": "centralized", "tokens": 16})
    assert state.version == 1
    np.testing.assert_array_equal(state.adapter["adapter"], [1, 1])
    assert state.meta["kind"] == "centralized"
    assert json.loads((tmp_path / "central" / "state.json").read_text())["receipts"]["0"]["kind"] == (
        "centralized"
    )


def test_local_controls_match_federated_steps_or_tokens():
    config = plan("gpu")
    steps = configure_control(config, "equal-steps")
    tokens = configure_control(config, "equal-tokens")
    shard = configure_control(config, "one-shard")
    assert steps["rounds"] == config["rounds"] == 2
    assert steps["partition"] == tokens["partition"] == "full"
    assert tokens["rounds"] == config["rounds"] * len(config["clients"]) == 6
    assert shard["rounds"] == config["rounds"] and shard["partition"] == "federated"
    assert tokens["local_steps"] * tokens["rounds"] == (
        config["local_steps"] * config["rounds"] * len(config["clients"])
    )
    small = load_plan(Path("configs/federation.yaml"), data_size="4096")
    matched = configure_control(small, "equal-tokens")
    assert matched["rounds"] == 75 and matched["local_steps"] == 32
    assert due(matched, 25) == [("validation", 40)]
    assert due(matched, 75) == [("validation", 40), ("validation", -1), ("test", -1)]
    with pytest.raises(ValueError, match="control must be"):
        configure_control(config, "union")
    combined = load_plan(Path("configs/federation.yaml"), "gpu_ane")
    assert configure_control(combined, "equal-tokens")["rounds"] == 75
    split = load_plan(Path("configs/federation.yaml"), "split")
    assert configure_control(split, "equal-tokens")["rounds"] == 125
    assert local_client_id(combined, None) == "m4-air-gpu_ane"
    assert local_client_id(load_plan(Path("configs/federation.yaml"), "ane"), None) == "m4-air-ane"
    assert local_client_id(split, "m4-air-ane") == "m4-air-ane"
    with pytest.raises(ValueError, match="pass --client"):
        local_client_id(split, None)


def test_engine_clients_need_float16_and_split_pairs_gpu_with_ane(tmp_path):
    split = plan("split")
    devices = [(row["machine"], row["device"]) for row in split["clients"]]
    assert devices == [
        ("m4-pro", "gpu"), ("m4-pro", "ane"),
        ("m4-air", "gpu"), ("m4-air", "ane"),
        ("m1-air", "gpu"),
    ]
    assert {row["compute_dtype"] for row in split["clients"] if row["device"] == "ane"} == {"float16"}
    assert [row["id"] for row in plan("ane")["clients"]] == ["m4-pro-ane", "m4-air-ane", "m1-air-ane"]
    body = yaml.safe_load(Path("configs/federation.yaml").read_text())
    body["machines"]["m4-pro"]["ane"]["compute_dtype"] = "bfloat16"
    path = tmp_path / "federation.yaml"
    path.write_text(yaml.safe_dump(body))
    with pytest.raises(ValueError, match="ane requires compute_dtype float16"):
        load_plan(path, "ane")
    assert len(load_plan(path, "gpu")["clients"]) == 3


def test_gpu_ane_and_split_keep_k32_and_chip_compress():
    combined = load_plan(Path("configs/federation.yaml"), "gpu_ane")
    assert len(combined["clients"]) == 3
    assert combined["local_steps"] == 32 and combined["rounds"] == 25
    assert {row["id"] for row in combined["clients"]} == {
        "m4-pro-gpu_ane", "m4-air-gpu_ane", "m1-air-gpu_ane"}
    assert {row["ane_compress"] for row in combined["clients"]} == {"auto"}
    assert {row["compute_dtype"] for row in combined["clients"]} == {"float16"}
    split = load_plan(Path("configs/federation.yaml"), "split")
    assert len(split["clients"]) == 5 and split["local_steps"] == 32
    assert [row["id"] for row in split["clients"]] == [
        "m4-pro-gpu", "m4-pro-ane", "m4-air-gpu", "m4-air-ane", "m1-air-gpu",
    ]
    m1 = [row for row in split["clients"] if row["machine"] == "m1-air"]
    assert all(row["grad_checkpoint"] is True for row in m1)
    assert all(row["weight"] == pytest.approx(0.2) for row in split["clients"])
    m4 = [row for row in split["clients"] if row["machine"] != "m1-air"]
    assert all(row["grad_checkpoint"] is False for row in m4)
    assert all(row["ane_compress"] == "auto" for row in split["clients"] if row["device"] == "ane")
    assert all(row["ane_compress"] is None for row in split["clients"] if row["device"] == "gpu")


def test_split_devices_can_restore_m1_ane(tmp_path):
    body = yaml.safe_load(Path("configs/federation.yaml").read_text())
    body["machines"]["m1-air"]["split"] = {
        "devices": ["gpu", "ane"],
        "gpu": {"grad_checkpoint": True},
        "ane": {"grad_checkpoint": True},
    }
    path = tmp_path / "federation.yaml"
    path.write_text(yaml.safe_dump(body))
    six = load_plan(path, "split")
    assert {row["id"] for row in six["clients"]} == {
        "m4-pro-gpu", "m4-pro-ane", "m4-air-gpu", "m4-air-ane", "m1-air-gpu", "m1-air-ane",
    }
    assert len(six["clients"]) == 6
    body["machines"]["m1-air"]["split"]["devices"] = ["ane", "ane"]
    path.write_text(yaml.safe_dump(body))
    with pytest.raises(ValueError, match="must not repeat"):
        load_plan(path, "split")


def test_tailscale_status_classifies_direct_derp_and_drops_addresses():
    snapshot = summarize_tailscale({
        "BackendState": "Running",
        "Self": {"HostName": "m4-air", "TailscaleIPs": ["100.64.0.1"]},
        "Peer": {
            "k1": {"HostName": "m4-pro", "Online": True, "Active": True,
                   "CurAddr": "203.0.113.10:41641", "Relay": "nyc",
                   "RxBytes": 10, "TxBytes": 20},
            "k2": {"HostName": "m1-air", "Online": True, "Active": True,
                   "CurAddr": "", "Relay": "nyc", "RxBytes": 1, "TxBytes": 2},
            "k3": {"HostName": "idle-mac", "Online": True, "Active": False,
                   "CurAddr": "", "Relay": "sfo", "PeerRelay": ""},
            "k4": {"DNSName": "peer-relay.tailnet.ts.net.", "Online": True,
                   "Active": True, "CurAddr": "", "Relay": "sfo",
                   "PeerRelay": "100.64.0.9:1"},
        },
    })
    encoded = json.dumps(snapshot)
    assert "203.0.113.10" not in encoded
    assert "100.64.0.1" not in encoded
    assert "100.64.0.9" not in encoded
    by_host = {row["host"]: row for row in snapshot["peers"]}
    assert by_host["m4-pro"]["path"] == "direct"
    assert by_host["m1-air"]["path"] == "derp"
    assert by_host["m1-air"]["relay"] == "nyc"
    assert by_host["idle-mac"]["path"] == "idle"
    assert by_host["peer-relay.tailnet.ts.net"]["path"] == "peer-relay"
    line = format_tailscale(snapshot)
    assert "m4-pro:direct" in line
    assert "m1-air:derp/nyc" in line


def test_signed_envelopes_and_safe_bind():
    raw = signed({"version": 1}, SECRET)
    assert verified(raw, SECRET) == {"version": 1}
    with pytest.raises(ValueError, match="authentication"):
        verified(raw, "wrong-token")
    assert bind_address("127.0.0.1") == "127.0.0.1"
    assert bind_address("100.64.0.1") == "100.64.0.1"
    for address in ["0.0.0.0", "8.8.8.8", "192.168.1.2"]:
        with pytest.raises(ValueError):
            bind_address(address)


def test_mlx_bfloat16_converts_to_numpy_float32():
    mx = pytest.importorskip("mlx.core")
    out = mlx_to_numpy(mx.array([1.0, -2.0], mx.bfloat16), mx)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [1.0, -2.0], atol=1e-2)


def test_fp16_compute_keeps_lora_and_adamw_float32():
    mx = pytest.importorskip("mlx.core")
    import mlx.optimizers as optim
    from mlx import nn
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.lora import LoRALinear

    from macreduce.federation.backend import apply_compute_dtype

    model = nn.Sequential(nn.Linear(64, 64), nn.Linear(64, 64))
    model.freeze()
    model.layers[1] = LoRALinear.from_base(model.layers[1], r=4, scale=2.0)
    apply_compute_dtype(model, mx, "float16")
    trainable = dict(tree_flatten(model.trainable_parameters()))
    assert trainable
    assert all(value.dtype == mx.float32 for value in trainable.values())
    assert model.layers[0].weight.dtype == mx.float16
    optimizer = optim.AdamW(learning_rate=1e-4, weight_decay=0.01)
    loss_and_grad = nn.value_and_grad(model, lambda m, x: (m(x).astype(mx.float32) ** 2).mean())
    x = (mx.random.normal((8, 64)) * 1e-3).astype(mx.float16)
    for _ in range(3):
        loss, grad = loss_and_grad(model, x)
        optimizer.update(model, grad)
        mx.eval(model.parameters(), optimizer.state)
    assert math.isfinite(loss.item())
    for _, value in tree_flatten(model.trainable_parameters()):
        assert np.isfinite(mlx_to_numpy(value, mx)).all()


def test_float32_and_header_validation_before_array_allocation():
    start = {"adapter": np.zeros(2, np.float32)}
    raw = pack_adapter(start)
    assert unpack_adapter(raw)["adapter"].dtype == np.float32
    with pytest.raises(ValueError, match="nonfinite"):
        pack_adapter({"adapter": np.array([np.nan])})
    parameters = ndarrays_to_parameters([np.zeros(2, np.float64)])
    with pytest.raises(ValueError, match="dtype/shape"):
        decode_parameters(parameters, ["adapter"], {"adapter": [2]})
    stream = io.BytesIO()
    np.lib.format.write_array_header_1_0(stream, {
        "descr": "<f4", "fortran_order": False, "shape": (10**12,),
    })
    with pytest.raises(ValueError, match="dtype/shape"):
        decode_parameters(Parameters([stream.getvalue()], "numpy.ndarray"),
                          ["adapter"], {"adapter": [2]})


def test_cached_result_lost_ack_and_optimizer_resume(tmp_path):
    config = plan()
    state = RunState(tmp_path / "server", config, DATA_HASH, {"adapter": np.zeros(2, np.float32)})
    clients = clients_for(tmp_path, config)
    strategy, jobs = jobs_for(state, clients)
    results = [(proxy, clients[int(proxy.cid)].fit(ins)) for proxy, ins in jobs]
    # Same logical round, new RPC nonce: use exact prepared delta and saved trainer state.
    _, ins = jobs[0]
    request = verified(ins.config["envelope"], SECRET)
    retry = FitIns(ins.parameters, {"envelope": signed({**request, "nonce": "retry"}, SECRET)})
    again = clients[0].fit(retry)
    assert again.parameters.tensors == results[0][1].parameters.tensors
    assert clients[0].backend.calls == 1
    strategy.aggregate_fit(1, results, [])
    assert state.version == 1
    np.testing.assert_array_equal(state.adapter["adapter"], [4, 4])
    logged = json.loads((tmp_path / "server" / "rounds.jsonl").read_text().splitlines()[0])
    assert logged["version"] == 1
    assert "barrier_s" in logged
    assert "join_s" in logged
    assert logged["clients"]["m4-air-gpu"]["tokens"] == 4
    peaks = {name: row["peak_memory_bytes"] for name, row in logged["clients"].items()}
    assert peaks == {"m4-pro-gpu": 1_000_000, "m4-air-gpu": 2_000_000, "m1-air-gpu": 3_000_000}
    # Simulate all processes restarting after commit but before clients learn the result.
    resumed = RunState(tmp_path / "server", config, DATA_HASH, resume=True)
    restored = clients_for(tmp_path, config)
    assert restored[0].backend.cursor == 2
    strategy, jobs = jobs_for(resumed, restored)
    results = [(proxy, restored[int(proxy.cid)].fit(ins)) for proxy, ins in jobs]
    strategy.aggregate_fit(1, results, [])
    assert resumed.version == 2
    np.testing.assert_array_equal(resumed.adapter["adapter"], [8, 8])
    assert restored[0].backend.cursor == 4
    assert SECRET not in (tmp_path / "server" / "state.json").read_text()


def test_incomplete_cohort_and_changed_identity_never_commit(tmp_path):
    config = plan()
    state = RunState(tmp_path / "server", config, DATA_HASH, {"adapter": np.zeros(2, np.float32)})
    clients = clients_for(tmp_path, config)
    strategy, jobs = jobs_for(state, clients)
    results = [(proxy, clients[int(proxy.cid)].fit(ins)) for proxy, ins in jobs[:2]]
    with pytest.raises(RuntimeError, match="incomplete"):
        strategy.aggregate_fit(1, results, [])
    assert state.version == 0
    with pytest.raises(ValueError, match="differs"):
        RunState(tmp_path / "server", config, "different-data", resume=True)
    body = strategy._body("hello")
    with pytest.raises(ValueError, match="run changed"):
        clients[0].get_properties(GetPropertiesIns({"envelope": signed(
            {**body, "run_id": "different"}, SECRET)}))


def test_commit_failure_replays_exact_prepared_results(tmp_path, monkeypatch):
    import macreduce.federation.state as persistence

    config = plan(rounds=1)
    state = RunState(tmp_path / "server", config, DATA_HASH, {"adapter": np.zeros(2, np.float32)})
    clients = clients_for(tmp_path, config)
    strategy, jobs = jobs_for(state, clients)
    results = [(proxy, clients[int(proxy.cid)].fit(ins)) for proxy, ins in jobs]
    real_write = persistence.atomic_write

    def fail_pointer(path, raw):
        if path.name == "state.json":
            raise OSError("injected disk failure")
        real_write(path, raw)

    with monkeypatch.context() as patch:
        patch.setattr(persistence, "atomic_write", fail_pointer)
        with pytest.raises(OSError):
            strategy.aggregate_fit(1, results, [])
    assert state.version == 0
    restored = RunState(tmp_path / "server", config, DATA_HASH, resume=True)
    strategy, jobs = jobs_for(restored, clients)
    results = [(proxy, clients[int(proxy.cid)].fit(ins)) for proxy, ins in jobs]
    strategy.aggregate_fit(1, results, [])
    assert restored.version == 1
    assert [client.backend.calls for client in clients] == [1, 1, 1]
    np.testing.assert_array_equal(restored.adapter["adapter"], [4, 4])


@pytest.mark.parametrize("mode", ["gpu", "gpu_ane", "ane", "split"])
def test_actual_flower_transport_concurrent_clients(tmp_path, mode):
    config = plan(mode, rounds=2)
    state = RunState(tmp_path / "server", config, DATA_HASH, {"adapter": np.zeros(2, np.float32)})
    clients = clients_for(tmp_path, config)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    address = f"127.0.0.1:{port}"
    errors = []
    tracker, uri = None, None
    if mode == "gpu" and importlib.util.find_spec("sqlalchemy") is not None:
        from macreduce.federation.tracking import Tracker

        uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
        tracker = Tracker(uri, state.meta["run_id"], "coordinator", config)
        for client in clients:
            client.tracking_uri = uri

    def server_run():
        try:
            serve(state, address, SECRET, None, tracker)
        except BaseException as exc:
            errors.append(exc)

    def worker_run(client):
        try:
            client_session(client, address)
        except BaseException as exc:
            errors.append(exc)

    server_thread = threading.Thread(target=server_run, daemon=True)
    server_thread.start()
    for _ in range(100):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=.1):
                break
        except OSError:
            time.sleep(.02)
    threads = [threading.Thread(target=worker_run, args=(client,), daemon=True) for client in clients]
    for thread in threads:
        thread.start()
    server_thread.join(timeout=20)
    for thread in threads:
        thread.join(timeout=5)
    assert not server_thread.is_alive()
    assert not any(thread.is_alive() for thread in threads)
    assert not errors, errors
    assert state.version == 2
    expected = 4 * np.mean(np.arange(1, len(clients) + 1))
    np.testing.assert_allclose(state.adapter["adapter"], [expected, expected])
    assert all(client.backend.calls == 2 for client in clients)
    if tracker is not None:
        for client in clients:
            client.close_tracking()
        from mlflow.tracking import MlflowClient

        history = MlflowClient(uri).get_metric_history
        assert [m.step for m in history(tracker.run_id, "round/barrier_s")] == [1, 2]
        assert len(history(tracker.run_id, "round/global_update_norm")) == 2
        worker = clients[0].root
        assert (worker / "system-summary.json").exists()
        runs = MlflowClient(uri).search_runs(
            [MlflowClient(uri).get_experiment_by_name("macreduce-federation").experiment_id])
        assert len(runs) == 1 + len(clients)
        assert all(run.info.status == "FINISHED" for run in runs)


def test_failed_local_round_restores_previous_trainer_state(tmp_path, monkeypatch):
    config = plan()
    state = RunState(tmp_path / "server", config, DATA_HASH, {"adapter": np.zeros(2, np.float32)})
    clients = clients_for(tmp_path, config)
    _strategy, jobs = jobs_for(state, clients)
    proxy, ins = jobs[0]
    client = clients[int(proxy.cid)]
    good_train = client.backend.train_round

    def fail_after_some_work(start, **kwargs):
        good_train(start, **kwargs)
        raise RuntimeError("injected local failure")

    with monkeypatch.context() as patch:
        patch.setattr(client.backend, "train_round", fail_after_some_work)
        with pytest.raises(RuntimeError, match="injected"):
            client.fit(ins)
    assert client.backend.cursor == 0
    assert client.meta["prepared_version"] is None
    client.fit(ins)
    assert client.backend.cursor == 2


@pytest.mark.parametrize(
    "device,microbatch,accumulation", [("gpu", 1, 1), ("gpu", 2, 2), ("gpu_ane", 1, 1), ("ane", 1, 1)]
)
def test_resident_mlx_optimizer_and_broadcast_resume(
    tmp_path, monkeypatch, device, microbatch, accumulation
):
    import os

    if os.environ.get("MACREDUCE_TEST_MLX") != "1":
        pytest.skip("opt-in MLX/ANE hardware test; unavailable devices are not a pass")
    import mlx.core as mx
    import mlx_lm.utils
    from mlx_lm.models.qwen3 import Model, ModelArgs

    args = ModelArgs(
        model_type="qwen3", hidden_size=64, num_hidden_layers=1, intermediate_size=128,
        num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=128, num_key_value_heads=2,
        max_position_embeddings=32, head_dim=16, tie_word_embeddings=True, rope_theta=10000.0,
    )
    tokenizer = SimpleNamespace(encode=lambda text: [2 + ord(c) % 100 for c in text], eos_token_id=1)
    monkeypatch.setattr(mlx_lm.utils, "load", lambda *a, **k: (Model(args), tokenizer))
    config = plan(device)
    config.update(max_seq_length=16, local_steps=1)
    # The reference schedule warms up over 300 steps, longer than this two-update test,
    # and resolve_schedule refuses that; a constant rate keeps the resume check meaningful.
    config["recipe"] = {**config["recipe"], "lr_schedule": None}
    spec = config["clients"][0]
    spec.update(microbatch=microbatch, accumulation=accumulation, compute_dtype="float16")
    records = [{"text": "tiny deterministic text"}] * 12
    first = ResidentLoraClient(config, spec, records)
    initial = first.setup()
    local, metrics = first.train_round(initial)
    assert metrics["tokens"] > 0
    from mlx.utils import tree_flatten
    # LoRA and AdamW stay float32 under float16 compute (87237d3); only the frozen base is cast.
    assert {str(value.dtype) for _, value in tree_flatten(first.model.trainable_parameters())} == {
        "mlx.core.float32"
    }
    first.save(tmp_path / "checkpoint")
    broadcast = {key: value + np.float32(1e-5) for key, value in local.items()}
    after, _ = first.train_round(broadcast)
    second = ResidentLoraClient(config, spec, records)
    second.setup()
    second.restore(tmp_path / "checkpoint")
    restored, _ = second.train_round(broadcast)
    for key in after:
        np.testing.assert_allclose(after[key], restored[key], atol=2e-5, rtol=2e-4)
    assert first.cursor == second.cursor == 2 * microbatch * accumulation
    assert int(np.array(first.optimizer.step)) == int(np.array(second.optimizer.step)) == 2
    if device in {"gpu_ane", "ane"}:
        assert second.placement()["device"] == device
        assert second.placement()["backward_calls"] >= 2
        assert second.placement()["ane_mask"] == "0x4"
        assert second.placement()["gpu_blocks"] == 0
    mx.eval(first.model.parameters(), second.model.parameters())


def test_int8_wire_roundtrips_through_flower_commit(tmp_path):
    config = plan(rounds=1, wire="int8")
    state = RunState(tmp_path / "server", config, DATA_HASH, {"adapter": np.zeros(2, np.float32)})
    clients = clients_for(tmp_path, config)
    strategy, jobs = jobs_for(state, clients)
    results = [(proxy, clients[int(proxy.cid)].fit(ins)) for proxy, ins in jobs]
    strategy.aggregate_fit(1, results, [])
    np.testing.assert_allclose(state.adapter["adapter"], [4, 4], atol=1e-5)
    assert clients[0].meta["metrics"]["wire"] == "int8"
    assert clients[0].meta["metrics"]["encoded_bytes"] < 4096


def test_explicit_objective_weights_are_used_not_hardware_or_token_counts(tmp_path):
    config = plan(rounds=1)
    for spec, weight in zip(config["clients"], [.5, .3, .2], strict=True):
        spec["weight"] = weight
    state = RunState(tmp_path / "server", config, DATA_HASH, {"adapter": np.zeros(2, np.float32)})
    clients = clients_for(tmp_path, config)
    strategy, jobs = jobs_for(state, clients)
    results = [(proxy, clients[int(proxy.cid)].fit(ins)) for proxy, ins in jobs]
    strategy.aggregate_fit(1, results, [])
    np.testing.assert_allclose(state.adapter["adapter"], [3.4, 3.4])


def test_heterogeneous_12288_plan_shards_and_eval_overlap_k():
    config = load_plan(Path("configs/federation.yaml"), data_size="12288", heterogeneous=True)
    assert config["mode"] == "gpu"
    assert config["aggregate"] == "fednova" and config["shard"] == "local-steps"
    by_id = {row["id"]: row for row in config["clients"]}
    assert by_id["m4-pro-gpu"]["local_steps"] == 96
    assert by_id["m4-air-gpu"]["local_steps"] == 80
    assert by_id["m1-air-gpu"]["local_steps"] == 32
    assert by_id["m4-air-gpu"]["eval_overlap_local_steps"] == 32
    assert by_id["m4-pro-gpu"]["weight"] == pytest.approx(96 / 208)
    counts = shard_counts(config, 12288)
    assert sum(counts) == 12288 and min(counts) >= 1
    assert counts[0] > counts[1] > counts[2]
    shards = [shard_indices(config, row["id"], 12288) for row in config["clients"]]
    assert sorted(functools.reduce(operator.iadd, shards, [])) == list(range(12288))
    assert local_steps_for(config, "m4-air-gpu", 11) == 32
    assert local_steps_for(config, "m4-air-gpu", 12) == 80
    assert local_steps_for(config, "m4-pro-gpu", 11) == 96
    with pytest.raises(ValueError, match="gpu or split"):
        load_plan(Path("configs/federation.yaml"), "ane", "12288", heterogeneous=True)
    with pytest.raises(ValueError, match="gpu or split"):
        load_plan(Path("configs/federation.yaml"), "gpu_ane", "12288", heterogeneous=True)


def test_heterogeneous_split_12288_machine_level_gpu_k():
    config = load_plan(Path("configs/federation.yaml"), "split", "12288", heterogeneous=True)
    assert config["aggregate"] == "fednova" and config["shard"] == "local-steps"
    by_id = {row["id"]: row for row in config["clients"]}
    assert list(by_id) == [
        "m4-pro-gpu", "m4-pro-ane", "m4-air-gpu", "m4-air-ane", "m1-air-gpu",
    ]
    assert by_id["m4-pro-gpu"]["local_steps"] == 96
    assert by_id["m4-pro-ane"]["local_steps"] == 32
    assert by_id["m4-air-gpu"]["local_steps"] == 80
    assert by_id["m4-air-ane"]["local_steps"] == 32
    assert by_id["m1-air-gpu"]["local_steps"] == 32
    assert by_id["m4-air-gpu"]["eval_overlap_local_steps"] == 32
    assert "eval_overlap_local_steps" not in by_id["m4-air-ane"]
    total = 96 + 32 + 80 + 32 + 32
    assert by_id["m4-pro-gpu"]["weight"] == pytest.approx(96 / total)
    assert by_id["m4-pro-ane"]["weight"] == pytest.approx(32 / total)
    counts = shard_counts(config, 12288)
    assert sum(counts) == 12288 and counts[0] == max(counts) and counts[1] < counts[0]
    shards = [shard_indices(config, row["id"], 12288) for row in config["clients"]]
    assert sorted(functools.reduce(operator.iadd, shards, [])) == list(range(12288))
    assert local_steps_for(config, "m4-air-gpu", 11) == 32
    assert local_steps_for(config, "m4-air-gpu", 12) == 80
    assert local_steps_for(config, "m4-air-ane", 11) == 32
    assert local_steps_for(config, "m4-pro-ane", 11) == 32


def test_fednova_commit_uses_dispatched_k_not_plain_mean(tmp_path):
    config = plan(rounds=1)
    config.update(heterogeneous=True, aggregate="fednova")
    for spec, steps in zip(config["clients"], [4, 2, 1], strict=True):
        spec["local_steps"] = steps
        spec["weight"] = steps / 7
    state = RunState(tmp_path / "server", config, DATA_HASH, {"adapter": np.zeros(2, np.float32)})
    clients = clients_for(tmp_path, config)
    strategy, jobs = jobs_for(state, clients)
    for _proxy, ins in jobs:
        body = verified(ins.config["envelope"], SECRET)
        assert body["local_steps"] in {4, 2, 1}
    results = [(proxy, clients[int(proxy.cid)].fit(ins)) for proxy, ins in jobs]
    strategy.aggregate_fit(1, results, [])
    np.testing.assert_allclose(state.adapter["adapter"], [33 / 7, 33 / 7])
    assert state.last_aggregate["kind"] == "fednova"
    assert state.last_aggregate["norm_ratio_vs_fedavg"] == pytest.approx((33 / 7) / (27 / 7))
    round_row = json.loads((tmp_path / "server" / "rounds.jsonl").read_text().splitlines()[-1])
    assert round_row["aggregate"]["kind"] == "fednova"
    assert set(round_row["clients"]["m4-pro-gpu"]) >= {"local_steps", "tokens", "weight"}


def test_heterogeneous_split_flower_commit_logs_k_and_fednova(tmp_path):
    config = load_plan(Path("configs/federation.yaml"), "split", "12288", heterogeneous=True)
    config.update(rounds=1, pack_sequences=False, wire="fp32", round_timeout=10, keep_generations=2)
    state = RunState(tmp_path / "server", config, DATA_HASH, {"adapter": np.zeros(2, np.float32)})
    clients = clients_for(tmp_path, config)
    strategy, jobs = jobs_for(state, clients)
    dispatched = {}
    for _proxy, ins in jobs:
        body = verified(ins.config["envelope"], SECRET)
        dispatched[body["client"]] = body["local_steps"]
        assert body["learning_rate"] is not None
    assert dispatched == {
        "m4-pro-gpu": 96, "m4-pro-ane": 32, "m4-air-gpu": 32, "m4-air-ane": 32, "m1-air-gpu": 32,
    }
    results = [(proxy, clients[int(proxy.cid)].fit(ins)) for proxy, ins in jobs]
    strategy.aggregate_fit(1, results, [])
    assert state.last_aggregate["kind"] == "fednova"
    assert np.isfinite(state.adapter["adapter"]).all()
    round_row = json.loads((tmp_path / "server" / "rounds.jsonl").read_text().splitlines()[-1])
    assert round_row["aggregate"]["kind"] == "fednova"
    assert round_row["clients"]["m4-pro-gpu"]["local_steps"] == 96
    assert round_row["clients"]["m4-air-gpu"]["local_steps"] == 32
    assert round_row["clients"]["m4-pro-ane"]["weight"] == pytest.approx(32 / 272)
