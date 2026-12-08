# Reproduce the 3-Chip Inference Study (H200, B200, B300) on Modal

Every figure, receipt, and physical silicon measurement in this study can be verified offline or reproduced live against **TSim (CPU)** and **Modal (H200, B200, B300)**. See [WRITEUP.md](WRITEUP.md) for results and [METHODOLOGY.md](METHODOLOGY.md) for the complete protocol.

---

## 1. Offline Archive & Figure Verification (0 accounts, ~2 seconds)

From the repository root, using Python 3.12+:

```sh
python 01-inference-optimization/check_archive.py
python -m pip install -r 01-inference-optimization/requirements-modal.txt
python 01-inference-optimization/plot_results.py
```

`check_archive.py` verifies all **120 source rounds**, **57 locked preregistered `.cubin` SHA-256 digests** (`20` H200, `19` B200, `18` B300), physical CUPTI correctness receipts, and the calibrated replay ([receipts/calibrated-replay.json](receipts/calibrated-replay.json)). `plot_results.py` regenerates the 3-chip SVG/PNG figures and [plots/paired-candidates.csv](plots/paired-candidates.csv).

---

## 2. Try It Yourself: TSim CPU vs. Modal GPU Side-by-Side

Compare **TSim on CPU** (`https://api.sim.theoric.com`) against a **physical Modal GPU** (`H200`, `B200`, or `B300`) on the **exact same SHA-256-matched `.cubin`** in one command.

### Setup (2 minutes)
1. Get a TSim API key at [sim.theoric.com/keys](https://sim.theoric.com/keys) and export it:
   ```sh
   export TSIM_API_KEY="tsim_live_..."
   ```
2. Install and authenticate Modal ([modal.com/docs/guide](https://modal.com/docs/guide)):
   ```sh
   python -m pip install -r 01-inference-optimization/requirements-modal.txt
   modal setup
   ```

### Option A: Run built-in study presets (baseline vs. winner)
```sh
# Preview CPU simulation only ($0 GPU spend, no Modal account required):
python 01-inference-optimization/modal_compare.py --chip h200 --preset rmsnorm --tsim-only

# Live side-by-side TSim CPU vs. Modal H200 / B200 / B300 (32 ns CUPTI + cold-L2):
modal run 01-inference-optimization/modal_compare.py --chip h200 --preset all
modal run 01-inference-optimization/modal_compare.py --chip b200 --preset all
modal run 01-inference-optimization/modal_compare.py --chip b300 --preset rmsnorm
```

### Option B: Bring your own CUDA kernel (`.cu`)
Edit [examples/custom_rmsnorm.cu](examples/custom_rmsnorm.cu) and [examples/custom_rmsnorm.spec.json](examples/custom_rmsnorm.spec.json) (e.g., change block size, vector width, or reduction strategy) — or pass your own `.cu` + JSON launch spec:

```sh
modal run 01-inference-optimization/modal_compare.py \
  --chip h200 \
  --cu 01-inference-optimization/examples/custom_rmsnorm.cu \
  --spec 01-inference-optimization/examples/custom_rmsnorm.spec.json \
  --output runs/custom_compare.json
```

`modal_compare.py` compiles your kernel once via TSim CPU (`POST /v2/compile`), runs TSim timing + architectural stall analysis on CPU (`POST /v2/evaluate`), submits that exact `.cubin` to Modal (`32 ns` CUPTI, `96/160 MiB` cold-L2 flush, 200 interleaved trials), and prints a side-by-side table of simulated µs vs. physical Modal µs, signed error %, and top stall reason.

---

## 3. Reproduce the Full Locked Modal Silicon Verification (`57` Kernels)

Verify all **57 SHA-256-locked `.cubin` binaries** (`20` H200, `19` B200, `18` B300) directly on Modal GPUs using `32 ns` CUPTI activity timestamps and cold-L2 flushes (`~$0.003–$0.005` GPU wall time per chip, `~$0.012` for all three):

```sh
# Dry run: inspect bundle digests, candidate counts, and estimated cost ($0 spent)
modal run 01-inference-optimization/modal_verify.py --chip all --dry-run

# Verify a single chip on Modal:
modal run 01-inference-optimization/modal_verify.py --chip h200
modal run 01-inference-optimization/modal_verify.py --chip b200
modal run 01-inference-optimization/modal_verify.py --chip b300

# Verify all three chips in parallel on Modal (writes runs/modal/<chip>-cupti.json + .sha256):
modal run 01-inference-optimization/modal_verify.py --chip all
```

`modal_verify.py` verifies bundle & binary SHA-256 digests before launching, runs the interleaved CUPTI sweep on Modal, checks for `2.048 µs` timer quantization, and prints a full **Sim vs. Modal Silicon Scorecard** (per-task MAE, Spearman `ρ`, `>10%` inversions, 3-launch chain span & kernel sum, and GPU wall cost).

---

## 4. Run a Fresh End-to-End CPU Campaign + Modal Verification

To re-compile and re-simulate all 40 candidates per chip from source via `https://api.sim.theoric.com` and then verify the newly generated preregistered bundle on Modal:

```sh
export TSIM_API_KEY="tsim_live_..."
python 01-inference-optimization/run_study.py --target nvidia/h200_sxm --output runs/h200
python 01-inference-optimization/run_study.py --target nvidia/b200_sxm --output runs/b200
python 01-inference-optimization/run_study.py --target nvidia/b300_sxm --output runs/b300

# Verify your freshly generated bundle on Modal:
modal run 01-inference-optimization/modal_verify.py \
  --chip h200 \
  --bundle runs/h200/preregistered.json \
  --output-dir runs/h200/modal
```

`reference/eval_candidate.py --help` documents the standalone CUDA, Triton, PTX, and Cubin single-candidate harness for extending the study with custom workloads and reference outputs.

---

## 5. Local Linux CUDA Host Verification (Optional, without Modal)

If you already have a provisioned Linux CUDA host with a matching H200, B200, or B300 GPU and CUDA 13 CUPTI libraries:

```sh
mkdir -p runs
python 01-inference-optimization/verify_silicon.py h200 --output runs/h200-cupti.json
python 01-inference-optimization/verify_silicon.py b200 --output runs/b200-cupti.json
python 01-inference-optimization/verify_silicon.py b300 --output runs/b300-cupti.json
```

Pass `--bundle runs/<chip>/preregistered.json` to verify fresh predictions.

---

## 6. Production Qwen3.5 Replay & Interactive Playground

- **Qwen3.5-27B vLLM capture:** The [H200 serving receipt](receipts/qwen35-vllm-h200.json) and [capture manifest](receipts/qwen35-capture-manifest.json) record the observed timing and exact-byte status (`1.46%` mean error on calibrated passing kernels). Supply independently obtained matching captures to replay locally:
  ```sh
  python 01-inference-optimization/replay_qwen.py --captures "$QWEN_CAPTURES" --output runs/qwen-h200
  ```
- **Browser Playground:** Inspect the [live archived RMSNorm baseline](https://sim.theoric.com/playground?preset=campaign-rmsnorm-naive&hw=H200) or browse all 120 campaign routes in [kernels/playground-links.json](kernels/playground-links.json).
