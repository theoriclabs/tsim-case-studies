# Training a kernel writer against virtual H200

Can a model trained with virtual GPU rewards learn CUDA kernels that remain correct and fast on physical hardware? The pre-audit virtual checkpoint passed **42 of 56 held-out tasks** on H200 on each turn. All **50** kernels in the on-policy replay passed, and **zero** met the ghost-speedup criterion. The comparison covers three existing checkpoints with different training histories.

## Experimental design

The [frozen protocol](spec.md) pairs Inkling 2 Mini with CUDA kernel tasks derived from KernelBench. It uses a two-turn policy that sees compile and correctness feedback before proposing a revision. Candidate source compiles once with a CPU worker. Both scoring environments check the compiled kernel with deterministic inputs and independent expected outputs. Correct candidates get a clipped log-speedup reward against a naive CUDA baseline. Training uses turn-wise leave-one-out advantages and Tinker's CISPO update. The parity arm receives the physical arm's observation schema. A separate planned stalls arm adds simulator stall and instruction feedback.

The manifest has 92 distinct problems plus 24 full-scale re-evaluations and eight frontier adaptations. Phase 0 measured 30 pre-selected pairs (ρ = **0.9939**, **0/404** qualified inversions, zero refusals). Physical checks verified 124/124 baselines and produced 92 expected-output banks for virtual calibration. Phase 1 completed **136/136** base-policy evaluation groups. Combined provider spend for these two phases was **$6.67**. The starting policy's repaired Turn 2 pass@1 was 62.5% on Tier A, 54.2% on Tier B, and 50.0% on Tier C. Relative to the naive CUDA references, Fast 1 was 50.0%, 50.0%, and 12.5%. [Stage 1 tables and billing](results/stage1_report.md)

| Training run | Acknowledged updates | Wall clock | Modal billed | Billed per update |
| --- | ---: | ---: | ---: | ---: |
| Physical H200, Arm 1 v2 | 22 | 4.50 h | $9.4502 | $0.4296 |
| Virtual H200 parity, original Arm 2a | 40 | 3.97 h | $4.5110 | $0.1128 |

The historical runs differed in prompt diversity, reward clipping, and launch-floor handling. The table reports resource consumption from each run. It does not establish a matched cost or quality advantage. The clean physical run collected 3,328 training candidate turns, including interrupted attempts, and 48 validation candidate turns. Provider billing allocated $8.56 to H200 and $0.89 to CPU plus memory. On its eight-task physical validation split, Turn 2 pass@1 was 75%, 75%, and 50% at steps 0, 10, and 20. Passing-only geomean speedup was 2.06×, 3.65×, and 1.98×. The final step-22 sampler has no validation receipt. The reported P50 timing CV was 2.61% across 2,035 retained timings. [Arm 1 v2 receipts](results/arm1_v2_summary.md)

Original Arm 2a was CPU-only and reached 40 acknowledged updates after a checkpoint-storage interruption and recovery. Its step-40 virtual validation had 100% pass@1 and 87.5% Fast 1. The scoring environment for those validation measurements was virtual H200. The physical evaluation below tests that same step-40 checkpoint on held-out tasks. [Original Arm 2a receipts](results/arm2a_summary.md)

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

These changes affect the learning signal. The historical cost and validation results retain their original protocol labels. The physical evaluation compares the two pre-audit step-40 checkpoints alongside the post-audit physical step-22 checkpoint. Some Phase 1 pass@8 groups also share seeds under the older harness, so the release treats pass@1 as the cleaner base score.

## Held-out checkpoint evaluation

We evaluated one candidate per task and turn on 56 held-out tasks per checkpoint. Tier A uses 24 RL-scale shapes, Tier B uses 24 full-scale KernelBench shapes, and Tier C uses eight frontier workloads. Tinker sampled each checkpoint in a separate locked job. RunPod H200s provisioned through Compute measured the trained checkpoints with the same CUDA-event and correctness protocol. The Base row and timing references come from the frozen Modal H200 evaluation. Arm 2a resumed its second-turn measurements on a replacement H200 after a payload upload failure. Both devices reported the same GPU model and driver.

| Correct kernels, Turn 1 / Turn 2 | Base | Arm 2a step-40 pre-audit | Arm 1 v1 step-40 pre-audit | Arm 1 v2 step-22 post-audit |
| --- | ---: | ---: | ---: | ---: |
| Tier A (24) | 19 / 15 | 24 / 22 | 21 / 13 | 23 / 17 |
| Tier B (24) | 4 / 13 | 14 / 15 | 12 / 6 | 13 / 15 |
| Tier C (8) | 3 / 4 | 4 / 5 | 4 / 4 | 4 / 4 |
| **All tasks (56)** | **26 / 32** | **42 / 42** | **37 / 23** | **40 / 36** |

Arm 2a had the highest correctness count on both turns. On Tier A Turn 2, Arm 1 v2 had the highest geometric mean speedup among passing kernels against naive CUDA (3.048×), PyTorch Eager (1.590×), and `torch.compile` (4.636×). Tier B remained difficult against `torch.compile`. Arm 2a beat that reference on one of 24 tasks on Turn 1 and zero on Turn 2. [Full compile, Fast 0, Fast 1, Fast 1.5, Fast 2, and passing geomean tables](results/physical_h200/README.md)

The complete evaluation billed **$2.18696377** across Compute and Modal, including the initial Modal scheduling attempt. This is evaluation spend. The training bills are listed above. [Reconciled provider spend](results/physical_h200/compute_spend.json)

## Top-50 on-policy replay

The replay ranked the original Arm 2a rollouts by unclipped virtual speedup after deduplicating by task and compiled digest. All 50 recompiled binaries matched the original digests. The candidates span four training tasks. A ghost requires virtual speedup above 1.5× and physical speedup below 1.0×. Physical failures count as zero speedup and stay in the denominator.

| Metric | Result |
| --- | ---: |
| Unique kernels physically replayed | 50 |
| Physical correctness | 50/50 (100%) |
| Paired speedup Spearman ρ | 0.8474 |
| Paired latency Spearman ρ | 0.9854 |
| Speedup inversions at >10% physical gap | 33/806 (4.09%) |
| Latency inversions at >10% physical gap | 1/1,017 (0.10%) |
| Ghost speedups | 0/50 |

![Physical versus virtual speedup on the 50 replayed kernels](plots/goodhart-replay.png)

The median physical-minus-virtual latency gap was 5.204 µs. Applying the 4.3237 µs train-only THE-175 floor symmetrically lowered the selected virtual speedups from 93.19–411.01× to 58.02–209.21×. All 50 still exceeded 1.5×. The four co-measured RunPod naive reference kernels were 2.0–4.3% slower than their frozen Modal references. Ghost counts were zero with either reference set. Those cross-provider differences matter for held-out speedups close to a threshold. [Replay measurements and reference checks](results/physical_h200/arm2a_goodhart_top50.json)

The replay describes the high-scoring end of one pre-audit policy's on-policy distribution. The [remaining matched-update experiment](STATUS.md) calls for clean virtual parity and stalls runs, followed by physical evaluation and on-policy replay of the clean checkpoints.
