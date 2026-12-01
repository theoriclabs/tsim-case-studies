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

## Verify the hosted TSim path

Create a TSim API key at [sim.theoric.com/keys](https://sim.theoric.com/keys) and load it into your shell as `TSIM_API_KEY`. From `harness/`, run:

```sh
python -m experiments.inkling2_rl.hosted_smoke
```

The smoke test compiles two small CUDA kernels via the hosted API and runs them through the RL evaluator. It checks all four input cases for the correct kernel, checks that the incorrect one receives zero reward, and prints the H200 timing and backend fingerprint. It uses the public API and synthetic inputs. It needs neither a local CUDA toolkit nor accounts on Modal or Tinker. Pass `--output PATH` to save a receipt and its SHA-256 sidecar. [Live smoke receipt](results/hosted_api_smoke_2026-12-01.json)

The receipt also records a check of the study's `kb1-021/train` baseline using the independent expected-output bank from Modal. All four cases passed. Hosted TSim reported 1.426 µs for the archived cubin, compared with 1.029 µs on the historical local simulator. Use fresh hosted preflight timings when training.

## Fresh calibration and training

Use your own [Modal](https://modal.com/docs/guide) workspace with H200 capacity and [Tinker](https://tinker-docs.thinkingmachines.ai/) account with access to Inkling 2 Mini. Load `TINKER_API_KEY` and `TSIM_API_KEY` into the shell. Run the following commands from `harness/`.

```sh
python -m experiments.inkling2_rl.tinker_policy
python -m experiments.inkling2_rl.tinker_sanity
python -m experiments.inkling2_rl.preflight --hosted-tsim
python -m experiments.inkling2_rl.eval_physical_h200
python -m experiments.inkling2_rl.report_results
```

Preflight compiles with the same Modal nvcc toolchain for both arms. It creates independent PyTorch expected outputs in your Modal workspace, verifies their digests, and submits the virtual H200 cases to the hosted API at `https://api.sim.theoric.com`. The API key stays on the machine running the harness. TSim receives candidate cubins, input tensors, and expected outputs through its authenticated blob endpoint. The physical baseline and evaluation still run on Modal H200.

The preflight checks the published calibration gate and records the API origin, reported simulator version, and a SHA-256 fingerprint of the H200 hardware specification. The virtual training arm checks the same fingerprint before starting. Hosted service updates can change results even when these public identifiers stay the same. Retain each fresh calibration and keep its working copy with the generated expected-output bank key. Recalibrate in a fresh working copy after a backend change. The shipped `results/` archive is for analysis. Fresh runs save receipts under the ignored `harness/experiments/inkling2_rl/results/` directory.

After preflight and base evaluation pass, run both arms at the same update count. The example limits below cap Modal compute at $25 and $5 respectively. Check hosted API and Tinker usage separately when comparing total cost. The historical 40-update CPU bill used a self-hosted TSim worker.

```sh
python -m experiments.inkling2_rl.train_tinker_rl --arm modal_h200 \
  --budget-usd 25 --max-steps 22 --max-wall-hours 4.5 --iso-checkpoint-step 22 --execute-training

python -m experiments.inkling2_rl.train_tinker_rl --arm tsim_parity --hosted-tsim \
  --budget-usd 5 --max-steps 22 --max-wall-hours 4.5 --iso-checkpoint-step 22 --execute-training
```

Check `run_result.json` for the completed update count and `checkpoints.jsonl` for the matched sampler. Use `--arm tsim_stalls --hosted-tsim` for the telemetry ablation and `--resume-dir` for an interrupted run with the same calibration and budget. For self-hosted TSim, omit `--hosted-tsim` from both preflight and virtual training and set `TSIM_SOURCE_DIR` to the matching simulator checkout, or supply an accessible `--cached-image tsim=IMAGE_ID`. Set `TSIM_API_URL` only to select another trusted HTTPS API origin.

## Blinded evaluation and replay

Freeze policy selection, compare the same held-out physical tiers and references, and assign hidden policy labels before inspecting the results. Set `CHECKPOINT` to a sampling checkpoint you can access and `ROLLOUTS` to the clean virtual run's private `rollouts.jsonl.gz`.

```sh
python -m experiments.inkling2_rl.eval_physical_h200 --checkpoint "$CHECKPOINT"
python -m experiments.inkling2_rl.eval_physical_h200 --audit "$ROLLOUTS"
```

The physical evaluator has a shared $5 final-evaluation ledger. Checkpoint and replay receipts use separate `phase4_checkpoint_*.json` and `phase4_goodhart_*.json` files, with SHA-256 sidecars. They share the final-evaluation ledger. The sanitized historical rollouts lack source bodies, so the Top-50 replay must use the fresh private rollout file. The [archived replay](results/physical_h200/arm2a_goodhart_top50.json) contains physical and virtual latencies and speedups. Running `python plot_results.py` from the study directory renders the archived replay. Use `--goodhart <report.json>` to render a fresh receipt.
