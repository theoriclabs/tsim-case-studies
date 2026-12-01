# TSim case studies

Two experiments test whether virtual GPU feedback can guide kernel optimization and provide a training signal for kernel-writing models. The repository contains code, archived receipts, and scripts to regenerate the figures on CPU. [TSim](https://sim.theoric.com/) · [Playground](https://sim.theoric.com/playground)

| Study | Measured result | Scope |
| --- | --- | --- |
| [Stall-guided inference optimization](01-inference-optimization/WRITEUP.md) | **3.94× H200** and **2.91× B300** three-launch speedup using CUPTI activity spans. All **38** preregistered candidates passed physical correctness. | Synthetic operator campaign at inference shapes. An earlier CUDA-event capture recorded 16.97× and 12.33× using a different timer. |
| [Inkling 2 Mini RL](02-rl-env-inkling2-study/WRITEUP.md) | The pre-audit virtual checkpoint passed **42/56** held-out tasks on physical H200 on each turn. **50/50** replayed kernels passed, with **0/50** ghost speedups. | Three existing checkpoints, 56 held-out tasks per checkpoint, and a Top-50 replay spanning four training tasks. The clean matched-update study is pending. |

The [inference reproduction guide](01-inference-optimization/README.md) and [RL reproduction guide](02-rl-env-inkling2-study/README.md) distinguish offline checks from live runs. Use `shasum -a 256 -c SHA256SUMS` to verify the archived evidence. See [provenance and notices](PROVENANCE.md).
