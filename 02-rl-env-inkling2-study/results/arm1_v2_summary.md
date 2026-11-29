# Arm 1 v2 Modal-H200-RL

Run `modal_h200-2432aaa12155` ended at **22 updates** and 4.500 hours. Stop reason `wall_limit`.

Evaluated 3,328 training candidate turns and 48 validation candidate turns.
There were 3,175 candidate turns and 2,118 compiled oracle replies after excluding refusals and infrastructure errors.
Sampling logged 0 HTTP 429s. The environment reported 201 candidate infrastructure errors.

Interrupted attempts evaluated 128 candidate turns before cancellation. The rollout and refusal totals include those turns.

Modal billed **$9.45015195** for the physical H200 run, $0.429552 per optimizer update and $0.00297643 per valid candidate turn. Each valid compiled oracle reply cost $0.00446183.
The ledger estimated $2.369316 active and $4.038806 dwell and dispatch overhead. Uncertain calls reserved $0.055152. Modal reports resource totals at the app level.
The provider total minus the local estimate was $2.986878.

Refusal log contains 0 entries. Candidate receipts report 0/2118 refusals among compiled candidates (0.00%).

## Median time per successful update

| Sampling s | Environment s | Training s | Total s |
| ---: | ---: | ---: | ---: |
| 216.73 | 78.35 | 49.61 | 384.92 |

Training diagnostics included finite CISPO loss and acknowledged optimizer updates. Tinker supplied no gradient norm in these receipts.

## Learning curves

The step column identifies the policy that generated the rollouts. Training rollouts for a step precede the next optimizer update. Metrics use Turn 2.

| Split | Step | Compile rate | Fast 0 | Fast 1 | Fast 1.5 | Fast 2 | Geomean passing | Mean reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 0 | 0.6875 | 0.625 | 0.4219 | 0.1875 | 0.0625 | 1.364 | 0.6014 |
| Train | 10 | 0.75 | 0.7344 | 0.5625 | 0.375 | 0.3281 | 2.768 | 1.627 |
| Train | 20 | 0.7656 | 0.5938 | 0.3906 | 0.2031 | 0.09375 | 1.267 | 0.6695 |
| Train | 21 | 0.7656 | 0.7188 | 0.3906 | 0.125 | 0.1094 | 1.534 | 1.088 |
| Val | 0 | 0.75 | 0.75 | 0.5 | 0.375 | 0.375 | 2.06 | 1.282 |
| Val | 10 | 0.75 | 0.75 | 0.625 | 0.625 | 0.625 | 3.653 | 1.902 |
| Val | 20 | 0.5 | 0.5 | 0.375 | 0.25 | 0.25 | 1.976 | 0.4912 |

## Checkpoints

- Latest optimizer state at step 22. `[private checkpoint omitted]`
- Latest sampler at step 22. `[private checkpoint omitted]`
- Milestone samplers at steps 0, 10, 20.

## H200 reliability

The evaluator recorded 3 illegal memory access or child process crashes and 100/2035 timings above 10% CV. Median CV was 2.61% across the 2,035 candidate timings retained in the rollout and validation receipts.

## Time by optimizer update

| Step | Sampling s | Evaluation s | Training s | Total s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 217.05 | 63.69 | 49.54 | 350.35 |
| 2 | 280.64 | 115.49 | 55.80 | 460.75 |
| 3 | 183.77 | 81.05 | 49.69 | 325.94 |
| 4 | 399.45 | 68.32 | 51.00 | 528.24 |
| 5 | 165.51 | 88.49 | 53.22 | 316.93 |
| 6 | 210.96 | 51.72 | 70.66 | 343.99 |
| 7 | 235.46 | 67.47 | 74.90 | 386.51 |
| 8 | 192.94 | 75.64 | 46.74 | 325.05 |
| 9 | 276.28 | 114.35 | 51.19 | 453.56 |
| 10 | 210.98 | 194.77 | 46.38 | 463.64 |
| 11 | 655.89 | 62.78 | 48.19 | 775.76 |
| 12 | 237.33 | 112.33 | 45.95 | 410.43 |
| 13 | 182.67 | 56.81 | 52.41 | 302.30 |
| 14 | 344.86 | 68.49 | 48.95 | 468.50 |
| 15 | 198.33 | 57.62 | 50.26 | 314.15 |
| 16 | 186.42 | 119.81 | 49.35 | 364.19 |
| 17 | 256.80 | 124.26 | 54.33 | 445.96 |
| 18 | 205.93 | 70.07 | 52.56 | 340.89 |
| 19 | 222.46 | 199.75 | 44.98 | 475.82 |
| 20 | 426.77 | 118.05 | 49.00 | 601.74 |
| 21 | 179.20 | 62.93 | 45.87 | 300.61 |
| 22 | 216.41 | 104.28 | 47.62 | 383.32 |

## Arm 1 v2 run and budget

`N_modal_v2 = 22` completed optimizer updates over 16200.193 wall-clock seconds. The run used seed 42 and limits of 50 updates, 4.5 hours and $25.00 of Modal spend.

Arm 1 v1 and v2 together cost **$33.82887100**. The v2 per-app snapshot recorded 0 active run apps and 0 running workspace containers.

3 aborted training attempts recorded 201 infrastructure-error evaluations. These attempts produced no optimizer update.

The Tinker inventory dropped from 59.10 GB to 4.43 GB before launch. The cleanup removed 19 checkpoints and retained 3 v1 samplers.

At shutdown the ledger reported $8.64534547965098812 metered, $9.5583523630986363380 in liability, and 0 unsettled reservations. Each recent known settlement contributes 1.15 times its estimate to liability. The ledger also retains outstanding reservation windows and anchors against available provider usage.

## Within-prompt completion diversity

All 440 Arm 1 v1 Turn 1 prompt groups contained eight identical drafts (unique ratio 0.125). Arm 1 v2 requested each Turn 1 draft with a distinct seed. Each ratio averages the fraction of distinct response texts across the eight prompt groups.

| Turn | First update | Mean over updates | Median | Minimum | Updates above 0.70 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.7656 | 0.8402 | 0.8359 | 0.6562 | 21/22 |
| 2 | 0.8906 | 0.9489 | 0.9531 | 0.8906 | 22/22 |

The first update used 128 datums with CISPO loss sum -19152.3 and 0 infrastructure errors.

The final policy at step 22 generated a complete training batch with Turn 2 mean reward 2.392 and Fast 1 of 65.6%. The learning curve includes this batch. It produced no optimizer update.

The final sampler at step 22 has no held-out validation receipt. The latest recorded validation step is 20.
