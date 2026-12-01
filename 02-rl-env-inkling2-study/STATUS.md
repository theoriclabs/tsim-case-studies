# Execution status

Audit source is `inkling2-rl` at `572ef36`. The post-audit implementation is `bc08613` plus the subsequent physical rerun. The frozen [spec](spec.md) includes the Phase 1 and Stage 3A sequencing amendments.

| Item | Status | Receipt or significance |
| --- | --- | --- |
| Phase 0 | Complete under the amended gate | 30/30 paired timings, 124/124 independent physical baselines, 92/92 verified output banks for virtual workloads, $2.59590581 Modal billed. |
| Phase 1 | Complete under the amended gate | 136/136 physical groups, $4.07169294 Modal billed. Pass@8 includes older duplicate-seed groups. |
| Arm 1 v1 | Superseded | Original sampling defect affected Turn 1. Its $24.37871905 spend is included in the joint Arm 1 ledger and excluded from the v2 run cost. |
| Arm 1 v2 | Clean post-audit run | 22 acknowledged updates, 4.500 h, $9.45015195 Modal billed. Steps 0/10/20 have validation and step 22 has a final sampler. Blind final eval remains pending. |
| Arm 2a original | Completed before the audit | 40 updates, 3.970 h, $4.51101979 Modal billed. Kept as historical throughput and virtual validation evidence. |
| Hosted TSim API | Live smoke passed | A correct and an incorrect kernel exercised the RL reward path. One study baseline also passed all four cases against the Modal output bank. Fresh hosted calibration and training remain pending. [Receipt](results/hosted_api_smoke_2026-12-01.json) |
| Arm 2a v2, Arm 2b | Pending | Re-run on an approved, pinned TSim build after the long-kernel drift decision in THE-253. |
| Blind final evaluation and Top-50 | Pending | Requires frozen checkpoints and raw clean on-policy candidates. |

## Remaining execution and estimates

| Run | Setup | Planning estimate | Spend limit |
| --- | --- | ---: | ---: |
| Clean parity Arm 2a v2 | Match seed, group size, decode settings and 22 updates to physical v2. Save the matched sampler. | **$2.481** at the old $4.51101979 / 40 update rate. **$4.511** at the same rate for 40 updates. Distinct-seed fan-out changes candidate cost. | The preregistered Arm 2a + 2b pool is $50. Propose $5 for the initial 22-update run and stop at the configured governor if it exhausts the budget. |
| Clean +Stalls Arm 2b | Keep optimizer and tasks fixed and add profiler diagnostics to Turn 2. | **$5–$10** from the preregistered ablation estimate. The new diagnostic overhead is unmeasured. | Within the same $50 virtual pool. |
| Blind physical comparison and Top-50 replay | Checkpoint eval on fixed physical tiers and replay of unique, highest-scoring clean virtual candidates. | **$5 combined** in the preregistration. The original base evaluation alone billed $4.07, so confirm scope and H200 availability before launching. | $5 combined ledger in the current evaluator. |

Planning estimates are projections. Before running the virtual arms, lock the TSim revision against THE-253 and check a fixed mix of short and long kernels against Phase 0. If the service or timing model changes, preserve the original calibration and record a new locked preflight for the new run. Check Tinker sampler/optimizer quota and provider capacity before spending. Allow one Tinker training job at a time. Freeze the comparison at a common acknowledged update, and record the final wall-clock and metered totals for each checkpoint.

The final scorecard needs per-tier physical pass@1, Fast 1 and speedup distributions, paired Top-50 timing and speedup Spearman, and the ghost-speedup denominator including physical failures. The current draft has no clean virtual policy-transfer or Goodhart values.
