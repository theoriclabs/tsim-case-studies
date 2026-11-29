# Inkling 2 Mini H200 experiment

Phase 0 **ok**
Phase 1 **ok**

| Preflight metric | Result |
| --- | ---: |
| spearman_rho | 0.9939 |
| inversion_rate | 0.0% |
| tsim_refusal_rate | 0.0% |
| unsupported_opcode_rate | 0.0% |
| tsim_median_cold_eval_s | 1.417 |
| tsim_median_candidate_s | 4.671 |
| h200_median_eval_s | 0.5298 |
| Paired audit timings | 30/30 |
| Qualified inverted pairs | 0/404 |
| Harness errors | 0 |

| Baseline receipts | Count |
| --- | ---: |
| Tasks attempted | 124 |
| H200 independently verified | 124/124 |
| Verified expected-output banks | 92/92 |
| TSim verified and timed | 92/92 |
| Eager and Inductor timings | 56/56 |

Calibration repairs with original attempts retained include `kb2-030/train`, `kb2-037/train`, `kb2-051/train`, `kb2-062/train`, `kb2-088/train`, `kb2-094/train`, `kb2-099/train`, `muse-qkv/tier_c`. The compilation receipt records the source and cubin digests.

Arm 0 completed **136/136** evaluation groups.

Tinker recorded 776 successful requests and 0 HTTP 429 responses. The median request wall time including queueing was 79.57 s.

## Arm 0 correctness and repair

| Split | Pass | Tasks | Turn 1 compile | Turn 1 Fast 0 | Turn 2 compile | Turn 2 Fast 0 | Repair |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tier_a | pass_at_1 | 24 | 79.2% | 79.2% | 62.5% | 62.5% | 60.0% |
| tier_a | pass_at_8 | 24 | 87.5% | 87.5% | 100.0% | 100.0% | 95.8% |
| tier_b | pass_at_1 | 24 | 16.7% | 16.7% | 58.3% | 54.2% | 65.0% |
| tier_b | pass_at_8 | 24 | 8.3% | 8.3% | 95.8% | 91.7% | 54.5% |
| tier_c | pass_at_1 | 8 | 37.5% | 37.5% | 50.0% | 50.0% | 20.0% |
| tier_c | pass_at_8 | 8 | 37.5% | 37.5% | 62.5% | 62.5% | 22.5% |
| train | train_sanity | 8 | 62.5% | 62.5% | 100.0% | 87.5% | 70.8% |
| val | pass_at_1 | 8 | 62.5% | 62.5% | 100.0% | 100.0% | 100.0% |
| val | pass_at_8 | 8 | 87.5% | 87.5% | 100.0% | 100.0% | 100.0% |

## Arm 0 speedup vs naive CUDA

| Split | Pass | Turn | Tasks with reference | Fast 1 | Fast 1.5 | Fast 2 | Geomean passing | Geomean all tasks |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tier_a | pass_at_1 | turn1 | 24 | 62.5% | 4.2% | 0.0% | 0.9554 | 0 |
| tier_a | pass_at_1 | turn2 | 24 | 50.0% | 29.2% | 25.0% | 1.593 | 0 |
| tier_a | pass_at_8 | turn1 | 24 | 66.7% | 4.2% | 0.0% | 0.9711 | 0 |
| tier_a | pass_at_8 | turn2 | 24 | 91.7% | 54.2% | 50.0% | 2.42 | 2.42 |
| tier_b | pass_at_1 | turn1 | 24 | 8.3% | 4.2% | 4.2% | 1.292 | 0 |
| tier_b | pass_at_1 | turn2 | 24 | 50.0% | 45.8% | 45.8% | 11.42 | 0 |
| tier_b | pass_at_8 | turn1 | 24 | 4.2% | 4.2% | 4.2% | 1.462 | 0 |
| tier_b | pass_at_8 | turn2 | 24 | 70.8% | 62.5% | 62.5% | 6.301 | 0 |
| tier_c | pass_at_1 | turn1 | 8 | 25.0% | 0.0% | 0.0% | 1.001 | 0 |
| tier_c | pass_at_1 | turn2 | 8 | 12.5% | 12.5% | 12.5% | 1.836 | 0 |
| tier_c | pass_at_8 | turn1 | 8 | 37.5% | 0.0% | 0.0% | 1.024 | 0 |
| tier_c | pass_at_8 | turn2 | 8 | 25.0% | 25.0% | 25.0% | 2.093 | 0 |
| train | train_sanity | turn1 | 8 | 50.0% | 0.0% | 0.0% | 1.043 | 0 |
| train | train_sanity | turn2 | 8 | 50.0% | 0.0% | 0.0% | 0.5399 | 0 |
| val | pass_at_1 | turn1 | 8 | 62.5% | 25.0% | 12.5% | 1.317 | 0 |
| val | pass_at_1 | turn2 | 8 | 75.0% | 50.0% | 50.0% | 2.283 | 2.283 |
| val | pass_at_8 | turn1 | 8 | 50.0% | 12.5% | 12.5% | 0.824 | 0 |
| val | pass_at_8 | turn2 | 8 | 87.5% | 62.5% | 50.0% | 1.979 | 1.979 |

## Arm 0 speedup vs PyTorch Eager

| Split | Pass | Turn | Tasks with reference | Fast 1 | Fast 1.5 | Fast 2 | Geomean passing | Geomean all tasks |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tier_a | pass_at_1 | turn1 | 24 | 41.7% | 12.5% | 0.0% | 0.623 | 0 |
| tier_a | pass_at_1 | turn2 | 24 | 37.5% | 20.8% | 16.7% | 0.744 | 0 |
| tier_a | pass_at_8 | turn1 | 24 | 41.7% | 12.5% | 0.0% | 0.5814 | 0 |
| tier_a | pass_at_8 | turn2 | 24 | 87.5% | 62.5% | 37.5% | 1.46 | 1.46 |
| tier_b | pass_at_1 | turn1 | 24 | 0.0% | 0.0% | 0.0% | 0.2202 | 0 |
| tier_b | pass_at_1 | turn2 | 24 | 4.2% | 0.0% | 0.0% | 0.4424 | 0 |
| tier_b | pass_at_8 | turn1 | 24 | 4.2% | 0.0% | 0.0% | 0.6365 | 0 |
| tier_b | pass_at_8 | turn2 | 24 | 4.2% | 0.0% | 0.0% | 0.3521 | 0 |
| tier_c | pass_at_1 | turn1 | 8 | 37.5% | 37.5% | 25.0% | 3.251 | 0 |
| tier_c | pass_at_1 | turn2 | 8 | 50.0% | 37.5% | 37.5% | 2.762 | 0 |
| tier_c | pass_at_8 | turn1 | 8 | 37.5% | 37.5% | 25.0% | 3.327 | 0 |
| tier_c | pass_at_8 | turn2 | 8 | 50.0% | 37.5% | 37.5% | 1.613 | 0 |
| train | train_sanity | turn1 | 0 | — | — | — | — | — |
| train | train_sanity | turn2 | 0 | — | — | — | — | — |
| val | pass_at_1 | turn1 | 0 | — | — | — | — | — |
| val | pass_at_1 | turn2 | 0 | — | — | — | — | — |
| val | pass_at_8 | turn1 | 0 | — | — | — | — | — |
| val | pass_at_8 | turn2 | 0 | — | — | — | — | — |

## Arm 0 speedup vs torch.compile

| Split | Pass | Turn | Tasks with reference | Fast 1 | Fast 1.5 | Fast 2 | Geomean passing | Geomean all tasks |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tier_a | pass_at_1 | turn1 | 24 | 58.3% | 45.8% | 37.5% | 1.872 | 0 |
| tier_a | pass_at_1 | turn2 | 24 | 45.8% | 45.8% | 41.7% | 2.212 | 0 |
| tier_a | pass_at_8 | turn1 | 24 | 62.5% | 54.2% | 33.3% | 1.62 | 0 |
| tier_a | pass_at_8 | turn2 | 24 | 91.7% | 91.7% | 75.0% | 4.262 | 4.262 |
| tier_b | pass_at_1 | turn1 | 24 | 0.0% | 0.0% | 0.0% | 0.2304 | 0 |
| tier_b | pass_at_1 | turn2 | 24 | 4.2% | 4.2% | 4.2% | 0.454 | 0 |
| tier_b | pass_at_8 | turn1 | 24 | 4.2% | 4.2% | 4.2% | 1.244 | 0 |
| tier_b | pass_at_8 | turn2 | 24 | 4.2% | 4.2% | 4.2% | 0.3748 | 0 |
| tier_c | pass_at_1 | turn1 | 8 | 37.5% | 37.5% | 37.5% | 2.599 | 0 |
| tier_c | pass_at_1 | turn2 | 8 | 37.5% | 37.5% | 37.5% | 1.884 | 0 |
| tier_c | pass_at_8 | turn1 | 8 | 37.5% | 37.5% | 37.5% | 2.659 | 0 |
| tier_c | pass_at_8 | turn2 | 8 | 50.0% | 37.5% | 37.5% | 1.205 | 0 |
| train | train_sanity | turn1 | 0 | — | — | — | — | — |
| train | train_sanity | turn2 | 0 | — | — | — | — | — |
| val | pass_at_1 | turn1 | 0 | — | — | — | — | — |
| val | pass_at_1 | turn2 | 0 | — | — | — | — | — |
| val | pass_at_8 | turn1 | 0 | — | — | — | — | — |
| val | pass_at_8 | turn2 | 0 | — | — | — | — | — |

Train sanity groups 8, with 1 all-fail, 4 mixed and 3 all-pass.

| Phase | Reserved or metered USD | Settled meter USD | Modal billed USD |
| --- | ---: | ---: | ---: |
| Phase 0 | 2.61055284853295124 | 2.61055284853295124 | 2.59590581 |
| Phase 1 | 3.92723058135835596 | 3.92723058135835596 | 4.07169294 |

Modal recorded **$6.66759875** for Stage 1. Stage 1c accounted for $3.02649452. The final Arm 0 resume accounted for $1.72005269. Stage 1b accounted for $1.13778124. Phase 0 accounted for $2.59590581 and Phase 1 for $4.07169294.
