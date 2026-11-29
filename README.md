# TSim case studies

Two experiments test whether virtual GPU feedback can guide kernel optimization and provide a training signal for kernel-writing models. The repository contains code, archived receipts, and scripts to regenerate the figures on CPU. [TSim](https://sim.theoric.com/) · [Playground](https://sim.theoric.com/playground)

| Study | Measured result | Scope |
| --- | --- | --- |
| [Stall-guided inference optimization](01-inference-optimization/WRITEUP.md) | **3.94× H200** and **2.91× B300** three-launch speedup using CUPTI activity spans. All **38** preregistered candidates passed physical correctness. | Synthetic operator campaign at inference shapes. An earlier CUDA-event capture recorded 16.97× and 12.33× using a different timer. |
| [Inkling 2 Mini RL](02-rl-env-inkling2-study/WRITEUP.md) | Preflight **ρ = 0.9939** on 30 physical/virtual pairs. The clean physical arm completed **22** updates for **$9.45** in Modal spend. | Historical virtual training completed 40 updates for $4.51 before the harness audit. Clean virtual reruns and blind physical policy transfer are pending. |

The [inference reproduction guide](01-inference-optimization/README.md) and [RL reproduction guide](02-rl-env-inkling2-study/README.md) distinguish offline checks from live runs. Use `shasum -a 256 -c SHA256SUMS` to verify the archived evidence. See [provenance and notices](PROVENANCE.md).
