# Reproduce the Inkling 2 Mini environment study

The [case study](WRITEUP.md), [frozen protocol](spec.md), and [execution status](STATUS.md) document the current results. The archived data and figures can be checked without connecting to Tinker, Modal, or TSim.

## Offline checks

From this directory, with Python 3.12 use the pinned environment from the archived study.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r harness/experiments/inkling2_rl/requirements.txt
python plot_results.py
cd harness
python -m pytest -q experiments/inkling2_rl/tests
python -m experiments.inkling2_rl.train_tinker_rl --help
python -m experiments.inkling2_rl.eval_physical_h200 --help
```

The harness tests cover data splits, candidate parsing, reward and rollout bookkeeping, budget accounting, and top-candidate deduplication with fixtures. The [archived results](results/) contain per-candidate metrics, per-update and validation logs, and provider snapshots. The public export omits generated candidate text, verbose compiler diagnostics, private resource IDs, checkpoint paths, and internal service configuration. The archived phase and run receipts retain their original preregistration and calibration references. [Export provenance](results/provenance.json) maps original digests to the public file digests.

## Fresh calibration and training

Run commands from `harness/`. Configure your Modal profile and set `TINKER_API_KEY` through your own shell or secret manager. Set `TSIM_SOURCE_DIR` to a compatible TSim source checkout at the revision recorded for your experiment so the Modal CPU worker can build the TSim image. An accessible Modal image can be supplied using `--cached-image tsim=IMAGE_ID`. The case-study checkout includes the TSim client; a live CPU worker additionally needs the simulator implementation or an accessible image. The nvcc and physical H200 worker paths use the CUDA image and compatible Modal capacity.

```sh
python -m experiments.inkling2_rl.tinker_policy
python -m experiments.inkling2_rl.tinker_sanity
python -m experiments.inkling2_rl.preflight
python -m experiments.inkling2_rl.eval_physical_h200
python -m experiments.inkling2_rl.report_results
```

The first two commands validate model and optimizer access. Preflight allocates physical H200 and CPU containers, builds expected-output banks for your own Modal workspace, and writes new locked receipts. The unqualified physical evaluator then evaluates the base policy. These runs write fresh outputs under the ignored `harness/experiments/inkling2_rl/results/` path. The separate archived `results/` directory is analysis input.

After confirming spend and simulator revision, run the matched experiment. Replace the example caps with the approved amounts. Example commands for two distinct arms follow. The planned physical match is 22 updates; actual run length is jointly limited by spend and wall clock.

```sh
python -m experiments.inkling2_rl.train_tinker_rl --arm modal_h200 \
  --budget-usd 25 --max-steps 22 --max-wall-hours 4.5 --iso-checkpoint-step 22 --execute-training

python -m experiments.inkling2_rl.train_tinker_rl --arm tsim_parity \
  --budget-usd 5 --max-steps 22 --max-wall-hours 4.5 --iso-checkpoint-step 22 --execute-training
```

Use `--arm tsim_stalls` for the ablation under its own approved cap. Use `--resume-dir` for an interrupted run on the same frozen input and budget. After the run stops, `arm1_report` for physical or `arm2a_report` for virtual reconciles an actual run directory with your Modal account.

## Blinded evaluation and replay

Freeze policy selection, compare the same held-out physical tiers and references, and assign hidden policy labels before inspecting the results. Set `CHECKPOINT` to a sampling checkpoint you can access and `ROLLOUTS` to the clean virtual run's private `rollouts.jsonl.gz`.

```sh
python -m experiments.inkling2_rl.eval_physical_h200 --checkpoint "$CHECKPOINT"
python -m experiments.inkling2_rl.eval_physical_h200 --audit "$ROLLOUTS"
```

The physical evaluator has a shared $5 final-evaluation ledger. Each invocation uses `phase4_final_eval.json` and its sidecar. Archive both files together under a policy- or audit-specific directory before starting the next invocation. Keep the ledger shared across invocations. The sanitized historical rollouts lack source bodies, so the Top-50 replay must use the fresh private rollout file. When an actual audit has landed and its file has been reviewed, pass its report to `python plot_results.py --goodhart <report.json>` from the study directory.
