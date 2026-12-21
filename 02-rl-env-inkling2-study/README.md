# Reproduce Study 02: Inkling 2 Mini RL Environment

See [WRITEUP.md](WRITEUP.md) for the headline policy-transfer and Goodhart-audit results, [results/physical_h200/README.md](results/physical_h200/README.md) for the full held-out physical H200 scorecards, and **[`../harbor-tsim-template/`](../harbor-tsim-template/README.md)** for four ready-to-run `gpus = 0` Harbor RL sample tasks (CUDA C++ & Triton 3.x) powered by `tsim-client` (`pip install https://sim.theoric.com/sdk/tsim_client-0.1.0-py3-none-any.whl`). Archived data, harness unit tests, and figures can be verified offline with zero external accounts.

## 1. Offline checks & figure regeneration

From `02-rl-env-inkling2-study/` (Python 3.10+):

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r harness/experiments/inkling2_rl/requirements.txt
python3 plot_results.py
cd harness
python3 -m pytest -q experiments/inkling2_rl/tests
python3 -m experiments.inkling2_rl.train_tinker_rl --help
python3 -m experiments.inkling2_rl.eval_physical_h200 --help
```

The test suite covers dataset splits, candidate extraction, reward and rollout bookkeeping, budget accounting, and Top-50 deduplication. The [archived results](results/) retain preflight correlation, held-out physical H200 evaluations, the Top-50 Goodhart replay, and aggregate resource snapshots (mapped in [results/provenance.json](results/provenance.json)).

## 2. Verify the hosted TSim RL evaluator (`$0` GPU)

Create a TSim API key at [sim.theoric.com/keys](https://sim.theoric.com/keys), export `TSIM_API_KEY`, and run from `harness/`:

```sh
export TSIM_API_KEY="tsim_live_..."
python3 -m experiments.inkling2_rl.hosted_smoke
```

The smoke check compiles a correct and an incorrect CUDA kernel via the hosted API, verifies deterministic reward grading across four test cases, and prints H200 timing and backend fingerprints—requiring neither a local CUDA toolkit nor Modal/Tinker accounts ([archived smoke receipt](results/hosted_api_smoke_2026-12-01.json)).

## 3. Running fresh RL training & physical H200 evaluation

To run fresh matched virtual vs. physical RL arms, configure your own [Modal](https://modal.com/docs/guide) workspace (H200 access) and [Tinker](https://tinker-docs.thinkingmachines.ai/) API key (`TINKER_API_KEY` + `TSIM_API_KEY`). From `harness/`:

```sh
# Preflight calibration and base evaluation
python3 -m experiments.inkling2_rl.preflight --hosted-tsim
python3 -m experiments.inkling2_rl.eval_physical_h200

# Matched-update training arms (example budgets: $25 physical / $5 virtual)
python3 -m experiments.inkling2_rl.train_tinker_rl --arm modal_h200 \
  --budget-usd 25 --max-steps 22 --max-wall-hours 4.5 --iso-checkpoint-step 22 --execute-training

python3 -m experiments.inkling2_rl.train_tinker_rl --arm tsim_parity --hosted-tsim \
  --budget-usd 5 --max-steps 22 --max-wall-hours 4.5 --iso-checkpoint-step 22 --execute-training
```

Pass `--arm tsim_stalls --hosted-tsim` to include per-PC architectural stall telemetry in Turn-2 feedback.

## 4. Blinded held-out evaluation & Top-50 Goodhart replay

```sh
python3 -m experiments.inkling2_rl.eval_physical_h200 --checkpoint "$CHECKPOINT"
python3 -m experiments.inkling2_rl.eval_physical_h200 --audit "$ROLLOUTS"
```

Run `python3 plot_results.py --goodhart <report.json>` from `02-rl-env-inkling2-study/` to render a fresh Goodhart scatter plot alongside the archived replay ([results/physical_h200/arm2a_goodhart_top50.json](results/physical_h200/arm2a_goodhart_top50.json)).
