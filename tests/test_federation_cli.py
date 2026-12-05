"""CLI defaults for coordinator address; no network or GPU."""

import argparse

from macreduce.federation.cli import add_parser


def _parse(monkeypatch, *argv, server="gautams-macbook-air-1:8765"):
    monkeypatch.setenv("MACREDUCE_FEDERATION_SERVER", server)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers(dest="command", required=True))
    return parser.parse_args(("federation", *argv))


def test_check_execute_skips_tcp_even_when_env_has_server(monkeypatch):
    args = _parse(monkeypatch, "check", "--mode", "gpu", "--execute", "--client", "m4-air-gpu")
    assert args.server is None


def test_check_bare_server_uses_env(monkeypatch):
    args = _parse(monkeypatch, "check", "--mode", "gpu", "--server")
    assert args.server == "gautams-macbook-air-1:8765"


def test_worker_server_defaults_from_env(monkeypatch):
    args = _parse(monkeypatch, "worker", "--client", "m4-air-gpu", "--output", "runs/x")
    assert args.server == "gautams-macbook-air-1:8765"


def test_worker_cli_overrides_env(monkeypatch):
    args = _parse(monkeypatch, "worker", "--server", "100.64.0.1:8765",
                  "--client", "m4-air-gpu", "--output", "runs/x")
    assert args.server == "100.64.0.1:8765"


def test_worker_reconnect_defaults_to_15_minutes(monkeypatch):
    args = _parse(monkeypatch, "worker", "--client", "m4-air-gpu", "--output", "runs/x")
    assert args.reconnect_seconds == 900


def test_local_control_defaults_to_air_gpu_and_needs_output(monkeypatch):
    args = _parse(monkeypatch, "local", "--data-size", "4096", "--output", "runs/packed-local")
    assert args.federation_action == "local"
    assert args.client is None
    assert args.output == "runs/packed-local"
    assert args.resume is False
    assert args.control == "equal-steps"


def test_evaluate_cli_replace_and_mode(monkeypatch):
    args = _parse(monkeypatch, "evaluate", "--mode", "ane", "--data-size", "4096",
                  "--output", "runs/packed-local-4096-ane", "--replace")
    assert args.federation_action == "evaluate"
    assert args.mode == "ane" and args.replace is True


def test_heterogeneous_flag_defaults_off(monkeypatch):
    args = _parse(monkeypatch, "coordinator", "--data-size", "12288",
                  "--output", "runs/federation-gpu-12288-k-shards")
    assert args.heterogeneous is False
    on = _parse(monkeypatch, "worker", "--heterogeneous", "--data-size", "12288",
                "--client", "m4-air-gpu", "--output", "runs/x")
    assert on.heterogeneous is True


def test_local_control_accepts_token_match_and_one_shard(monkeypatch):
    tokens = _parse(monkeypatch, "local", "--output", "runs/tok", "--control", "equal-tokens")
    shard = _parse(monkeypatch, "local", "--output", "runs/shard", "--control", "one-shard",
                   "--client", "m1-air-gpu")
    assert tokens.control == "equal-tokens"
    assert shard.control == "one-shard" and shard.client == "m1-air-gpu"
