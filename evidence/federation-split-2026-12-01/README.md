# Six-client `--mode split` stall, 1 December 2026

**Measured / exact scope:** Flower/Tailscale six-identity split, run `0db0ca5e-20fb-43d0-9bd5-f042a13903ea`, plan hash `9f057f3b…`. Coordinator `version` 0. No round committed. Tensors and terminals: gitignored `runs/federation-split/`. Synthesis: [wiki/experiments/2026-12-01-six-client-split-stall.md](../../wiki/experiments/2026-12-01-six-client-split-stall.md).

M1 ANE never printed `ready`. Team report: engine stack did not initialize under system pressure on the 8 GB Mac (GPU worker already loaded). That stall is why default split became five clients (`split.devices: [gpu]` on the M1).
