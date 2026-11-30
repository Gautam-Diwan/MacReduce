"""The trainer config reaches the Neural Engine placement, and stray engine options are refused."""

import importlib.util
from pathlib import Path

import pytest
import yaml


def _main_module():
    spec = importlib.util.spec_from_file_location("macreduce_main_script", Path("main.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ane28_smoke_differs_from_the_gpu_ane_smoke_only_in_placement_and_output():
    ane = yaml.safe_load(Path("configs/M4_16GB/smoke_ane28.yaml").read_text())
    combined = yaml.safe_load(Path("configs/M4_16GB/smoke_gpu_ane.yaml").read_text())
    assert ane["placement"] == {"mode": "gpu_ane", "ane_layers": 28}
    assert ane["logging"]["dir"] == "evidence/M4_16GB/smoke_ane28"
    for section in ("data", "model", "training", "infrastructure", "checkpoint"):
        assert ane[section] == combined[section], section


def test_engine_options_are_read_only_when_set():
    ane_placement = _main_module().ane_placement
    assert ane_placement({"mode": "gpu_ane"}) == {}
    assert ane_placement({"mode": "gpu_ane", "ane_layers": None, "ane_buckets": None}) == {}
    assert ane_placement({"ane_layers": 28}) == {"ane_layers": 28}
    assert ane_placement({"ane_buckets": [128, "256"]}) == {"ane_buckets": (128, 256)}
    assert ane_placement({"ane_buckets": []}) == {"ane_buckets": ()}


def test_train_passes_engine_options_to_the_curve(monkeypatch, tmp_path):
    main = _main_module()
    seen = {}

    def fake_run_curve(output, data_dir, **kwargs):
        seen.update(kwargs)
        return {"status": "ok"}

    monkeypatch.setattr(main, "run_curve", fake_run_curve)
    config = yaml.safe_load(Path("configs/M4_16GB/smoke_ane28.yaml").read_text())
    config["infrastructure"]["memory_limit_bytes"] = 1
    main.train(config, tmp_path)
    assert seen["placement"] == "gpu_ane"
    assert seen["ane_layers"] == 28
    assert "ane_buckets" not in seen
    seen.clear()
    combined = yaml.safe_load(Path("configs/M4_16GB/smoke_gpu_ane.yaml").read_text())
    combined["infrastructure"]["memory_limit_bytes"] = 1
    main.train(combined, tmp_path)
    assert "ane_layers" not in seen
    assert "ane_buckets" not in seen


def test_curve_refuses_engine_options_on_the_gpu_placement(tmp_path):
    from macreduce.train.curve import run_curve

    with pytest.raises(ValueError, match="need placement gpu_ane"):
        run_curve(tmp_path, tmp_path, memory_limit_bytes=1, placement="gpu", ane_layers=28)


def test_engine_placement_needs_a_positive_block_count():
    from macreduce.train.finetune import AnePlacement

    assert AnePlacement() == AnePlacement(layers=1, buckets=None)
    with pytest.raises(ValueError, match="must be positive"):
        AnePlacement(layers=0)


def test_run_lora_hands_the_engine_placement_to_the_trainer(monkeypatch, tmp_path):
    from macreduce.train import finetune

    seen = {}

    def fake_run_lora(*args, **kwargs):
        seen.update(kwargs)
        return {"status": "ok"}

    monkeypatch.setattr(finetune, "_run_lora", fake_run_lora)
    placement = finetune.AnePlacement(layers=28, buckets=(128,))
    finetune.run_lora(tmp_path, tmp_path, ane=placement)
    assert seen["ane"] == placement
    finetune.run_lora(tmp_path, tmp_path)
    assert seen["ane"] is None
