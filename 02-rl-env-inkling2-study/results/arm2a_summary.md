# Arm 2a TSim-H200-RL Parity

Run `tsim_parity-6a3b7e57990b` ended at **40 updates** and 3.970 hours. Stop reason `wall_limit`.

Evaluated 5,184 training candidate turns and 80 validation candidate turns.
There were 5,264 candidate turns and 4,085 compiled oracle replies after excluding refusals and infrastructure errors.
Sampling logged 0 HTTP 429s. The environment reported 0 candidate infrastructure errors.

Tinker closed the training client at step 20 when the organization reached its free checkpoint-storage limit. The optimizer state at that step was verified in Tinker.

Tinker verified removal of 19 superseded recovery states and retention of 5 protected checkpoint paths before resume.

The wall-clock cutoff cancelled an update after 64 candidate turns had been evaluated. The rollout and refusal totals include those turns.

Modal billed **$4.51101979** for the CPU-only run, $0.112775 per optimizer update and $0.00085696 per valid candidate turn. Each valid compiled oracle reply cost $0.00110429.
The ledger estimated $1.101849 active and $1.885545 dwell and dispatch overhead. Uncertain calls reserved $0.162771. Modal reports resource totals at the app level.
The provider total minus the local estimate was $1.360855.

Refusal log contains 0 entries. Candidate receipts report 0/4133 refusals among compiled candidates (0.00%).

## Median time per successful update

| Sampling s | Environment s | Training s | Total s |
| ---: | ---: | ---: | ---: |
| 127.59 | 111.17 | 45.72 | 302.57 |

Training diagnostics included finite CISPO loss and acknowledged optimizer updates. Tinker supplied no gradient norm in these receipts.

## Learning curves

The step column identifies the policy that generated the rollouts. Training rollouts for a step precede the next optimizer update. Metrics use Turn 2.

| Split | Step | Compile rate | Fast 0 | Fast 1 | Fast 1.5 | Fast 2 | Geomean passing | Mean reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 0 | 0.6719 | 0.6094 | 0.4219 | 0.1719 | 0.125 | 1.408 | 0.5901 |
| Train | 10 | 0.7969 | 0.7969 | 0.6875 | 0.6875 | 0.6719 | 7.395 | 2.732 |
| Train | 20 | 0.9219 | 0.8594 | 0.5781 | 0.25 | 0.25 | 2.087 | 1.542 |
| Train | 30 | 0.9219 | 0.9219 | 0.5938 | 0.2031 | 0.2031 | 1.257 | 1.372 |
| Train | 39 | 0.9531 | 0.8594 | 0.7188 | 0.5938 | 0.5 | 3.902 | 2.266 |
| Val | 0 | 0.5 | 0.375 | 0.25 | 0.25 | 0.25 | 4.049 | 0.6066 |
| Val | 10 | 0.625 | 0.625 | 0.5 | 0.5 | 0.5 | 6.316 | 1.912 |
| Val | 20 | 1 | 1 | 0.875 | 0.5 | 0.5 | 3.006 | 2.588 |
| Val | 30 | 1 | 0.875 | 0.875 | 0.75 | 0.75 | 8.624 | 3.595 |
| Val | 40 | 1 | 1 | 0.875 | 0.625 | 0.625 | 4.778 | 3.256 |

## Checkpoints

- Latest optimizer state at step 40. `[private checkpoint omitted]`
- Latest sampler at step 40. `[private checkpoint omitted]`
- Milestone samplers at steps 0, 10, 20, 30, 40.
