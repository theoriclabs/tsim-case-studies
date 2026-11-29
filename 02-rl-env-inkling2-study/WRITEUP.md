# Training a kernel writer against virtual H200

Can a model trained with virtual GPU rewards learn CUDA kernels that remain correct and fast on physical hardware? This study separates the offline alignment of timing, the cost to generate training feedback, and the final blinded policy comparison. We report observed calibration, the base model's physical eval, and two training runs with different protocol versions. The trained-policy comparison is pending.

## Experimental design

The [frozen protocol](spec.md) pairs Inkling 2 Mini with CUDA kernel tasks derived from KernelBench. It uses a two-turn policy that sees compile and correctness feedback before proposing a revision. Candidate source compiles once with a CPU worker. Both scoring environments check the compiled kernel with deterministic inputs and independent expected outputs. Correct candidates get a clipped log-speedup reward against a naive CUDA baseline. Training uses turn-wise leave-one-out advantages and Tinker's CISPO update. The parity arm receives the physical arm's observation schema. A separate planned stalls arm adds simulator stall and instruction feedback.

The manifest has 92 distinct problems plus 24 full-scale re-evaluations and eight frontier adaptations. Phase 0 measured 30 pre-selected pairs (ρ = **0.9939**, **0/404** qualified inversions, zero refusals). Physical checks verified 124/124 baselines and produced 92 expected-output banks for virtual calibration. Phase 1 completed **136/136** base-policy evaluation groups. Combined provider spend for these two phases was **$6.67**. The starting policy's repaired Turn 2 pass@1 was 62.5% on Tier A, 54.2% on Tier B, and 50.0% on Tier C. Relative to the naive CUDA references, Fast 1 was 50.0%, 50.0%, and 12.5%. [Stage 1 tables and billing](results/stage1_report.md)

| Training run | Acknowledged updates | Wall clock | Modal billed | Billed per update |
| --- | ---: | ---: | ---: | ---: |
| Physical H200, Arm 1 v2 | 22 | 4.50 h | $9.4502 | $0.4296 |
| Virtual H200 parity, original Arm 2a | 40 | 3.97 h | $4.5110 | $0.1128 |

The historical runs differed in prompt diversity, reward clipping, and launch-floor handling. The table reports resource consumption from each run. It does not establish a matched cost or quality advantage. The clean physical run collected 3,328 training candidate turns, including interrupted attempts, and 48 validation candidate turns. Provider billing allocated $8.56 to H200 and $0.89 to CPU plus memory. On its eight-task physical validation split, Turn 2 pass@1 was 75%, 75%, and 50% at steps 0, 10, and 20. Passing-only geomean speedup was 2.06×, 3.65×, and 1.98×. The final step-22 sampler has no validation receipt. The reported P50 timing CV was 2.61% across 2,035 retained timings. [Arm 1 v2 receipts](results/arm1_v2_summary.md)

Original Arm 2a was CPU-only and reached 40 acknowledged updates after a checkpoint-storage interruption and recovery. Its step-40 virtual validation had 100% pass@1 and 87.5% Fast 1. The scoring environment was virtual H200. Physical transfer is unmeasured. [Original Arm 2a receipts](results/arm2a_summary.md)

![Validation quality over dollars and hours split by scoring environment](plots/validation-efficiency.png)

The cost curves use the cumulative local meter at each validation checkpoint. Provider billing gives the reconciled total by resource. The [cost breakdown](plots/environment-cost.png) shows provider resource totals and the local estimates of active execution and dwell or dispatch overhead. These estimates cannot be resolved to per-update provider charges. The [step-throughput figure](plots/step-throughput.png) excludes attempts without an acknowledged optimizer update.

## The audit changed the experiment

| Issue | Finding | Change before Arm 1 v2 |
| --- | --- | --- |
| THE-173 | The sampling engine reused a seed across each multi-completion call. All eight Turn 1 drafts were identical in 312/312 audited Arm 2a groups. | Sample with distinct per-draft seeds and record within-prompt diversity. Arm 1 v2 averaged 0.840 distinct fractions in Turn 1 and 0.949 in Turn 2. |
| THE-174 | The 16× ceiling flattened reward across 15.7% of all-correct groups. | Increase the log₂ speedup cap from 4 to 8. |
| THE-175 | Short physical CUDA-event timings include a launch floor absent from the virtual reward. | Estimate the floor from train-only short baselines and apply it symmetrically. Retain raw device timing. |
| THE-176 | Duplicate kernels and missing raw durations could bias a Top-50 replay. | Deduplicate by task and compiled digest, rank by unclipped speedup, and record both backends' latency and speedup. |
| THE-177 | A long candidate could consume a full virtual batch's deadline. | Cap candidate evaluations separately and retain typed timeout outcomes. |

These changes affect the learning signal. The pre-audit virtual result remains a systems observation, and the clean Arm 1 run anchors the physical side of the next controlled experiment. Some Phase 1 pass@8 groups also share seeds under the older harness, so the release treats pass@1 as the cleaner base score.

## Outcomes awaiting physical measurement

The [run status and budgets](STATUS.md) specify the clean parity and stalls arms, checkpoint comparison, and Top-50 physical replay. The final evaluator scores checkpoints against the same physical tasks with matched decoding. The Goodhart replay takes unique high-scoring compiled candidates and reports the number physically correct, paired Spearman correlations, and ghost speedups (virtual >1.5× with physical <1.0×, including physical failures in that rate). Figure generation accepts a real replay receipt. There is no policy-transfer or ghost-speedup conclusion until those measurements exist.
