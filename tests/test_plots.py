from macreduce.observe.plots import write_federation_figures, write_run_figures


def test_run_figures_cover_loss_energy_memory_and_latency(tmp_path):
    history = {
        "train": [
            {
                "iteration": 10,
                "train_loss": 4.2,
                "iterations_per_second": 2.0,
                "tokens_per_second": 400.0,
                "peak_memory": 1.2,
            },
            {
                "iteration": 20,
                "train_loss": 3.8,
                "iterations_per_second": 2.5,
                "tokens_per_second": 500.0,
                "peak_memory": 1.4,
            },
        ],
        "validation": [
            {"iteration": 10, "val_loss": 4.0, "val_perplexity": 54.6, "val_time": 1.2},
            {"iteration": 20, "val_loss": 3.7, "val_perplexity": 40.4, "val_time": 1.1},
        ],
    }
    samples = [
        {"t": 1000.0, "gpu": 10.0, "ane": 0.0, "memory_used_bytes": 8e9},
        {"t": 1001.0, "gpu": 12.0, "ane": 0.4, "memory_used_bytes": 9e9},
        {"t": 1002.0, "gpu": 11.0, "ane": 0.5, "memory_used_bytes": 9.2e9},
    ]
    written = write_run_figures(tmp_path, history, samples)
    names = {path.name for path in written}
    assert names == {
        "loss.png",
        "perplexity.png",
        "energy.png",
        "memory.png",
        "latency.png",
    }
    assert all(path.read_bytes().startswith(b"\x89PNG") for path in written)


def test_federation_figures_use_system_jsonl_keys(tmp_path):
    samples = tmp_path / "system.jsonl"
    steps = tmp_path / "steps.jsonl"
    samples.write_text(
        '{"t": 1000.0, "sys/power_gpu_w": 8.0, "sys/power_ane_w": 1.2, '
        '"sys/gpu_active_pct": 40.0, "sys/memory_used_gb": 9.0}\n'
        '{"t": 1002.0, "sys/power_gpu_w": 9.0, "sys/power_ane_w": 1.5, '
        '"sys/gpu_active_pct": 70.0, "sys/memory_used_gb": 9.2}\n'
        '{"t": 1004.0, "sys/power_gpu_w": 7.0, "sys/power_ane_w": 1.1, '
        '"sys/gpu_active_pct": 55.0, "sys/memory_used_gb": 9.1}\n'
    )
    steps.write_text(
        '{"update": 1, "loss": 4.1, "tokens": 512, "seconds": 1.0}\n'
        '{"update": 2, "loss": 3.9, "tokens": 512, "seconds": 0.9}\n'
    )
    written = write_federation_figures(tmp_path)
    names = {path.name for path in written}
    assert names >= {"energy.png", "memory.png", "latency.png", "loss.png", "utilization.png"}
    assert all(path.read_bytes().startswith(b"\x89PNG") for path in written)
