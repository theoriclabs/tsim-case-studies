# Reproduce the inference study

## Offline

From the standalone repository root, use Python 3.12 or newer.

```sh
python 01-inference-optimization/check_archive.py
python -m pip install matplotlib==3.11.2
python 01-inference-optimization/plot_results.py
```

The archive check matches each physical measurement to the preregistered Cubin digest, archived round, and CUDA source. The [release provenance map](receipts/release-provenance.json) associates the public receipt exports with their original hashes. `kernels/index.json` records source provenance and launch geometry for all 80 rounds. The figures under `plots/` are SVG and 300 dpi PNG. Their paired table covers 20 H200 and 18 B300 measurements.

## CPU simulation

Use an authenticated CPU-hosted TSim v2 service that supports both targets. Set `TSIM_API_KEY` in your shell or secret manager. Set `TSIM_API_URL` to choose the simulator revision and environment. The default endpoint is `https://api.sim.theoric.com`. The runner uses Python standard library, deterministic inputs, and archived CUDA C++ variants.

```sh
python 01-inference-optimization/run_study.py --target nvidia/h200_sxm --output runs/h200
python 01-inference-optimization/run_study.py --target nvidia/b300_sxm --output runs/b300
```

Each output directory must be new. It contains full correctness and timing replies per candidate, a summary, and a hash-locked preregistered bundle. The current server and compiler can produce results different from the archival revision. Compare candidate and artifact hashes before comparing timing. `reference/eval_candidate.py --help` documents the original CUDA, Triton, PTX, and Cubin single-candidate harness for extending the study with a real workload and expected output buffers.

## Physical verification

Run on an already provisioned Linux CUDA host with the matching GPU, driver, CUDA 13 CUPTI libraries, and enough memory for the cold-L2 flush. The application launches one interleaved verification sweep across the locked variants. It does not start a cloud instance.

```sh
python 01-inference-optimization/verify_silicon.py h200 --output runs/h200-cupti.json
python 01-inference-optimization/verify_silicon.py b300 --output runs/b300-cupti.json
```

Create `runs/` first if you skipped CPU simulation. Use `--bundle runs/<gpu>/preregistered.json` to verify fresh predictions after saving the sidecar. The receipt records the hardware, launch settings, allclose results, kernel percentiles, and chain span. The report's GPU cost field uses the historical rate card.

## Production fixtures and Playground

The [H200 serving receipt](receipts/qwen35-vllm-h200.json) contains timing and exact-byte status from the observed Qwen3.5 launches. The [capture manifest](receipts/qwen35-capture-manifest.json) records four passing launch configurations and their Cubin digests. The public archive omits the Qwen codegen artifacts and device buffers. See [provenance](../PROVENANCE.md).

The optional virtual replay requires independently obtained capture files. Supply a directory containing the named Cubins and each launch's `<tag>/in*.bin` and `<tag>/out*.bin` buffers. The runner checks the Cubin digests against the manifest.

```sh
python 01-inference-optimization/replay_qwen.py --captures "$QWEN_CAPTURES" --output runs/qwen-h200
```

The offline figures and receipts can be reproduced without these capture files. A paired B300 performance run remains open.

The [live archived RMSNorm baseline](https://sim.theoric.com/playground?preset=campaign-rmsnorm-naive&hw=H200) uses the legacy preset slug `campaign-rmsnorm-naive`. Its catalog route is `/playground/k/campaign-rmsnorm-naive`. See [the route manifest](kernels/playground-links.json) for catalog linkage by target, task, and round.
