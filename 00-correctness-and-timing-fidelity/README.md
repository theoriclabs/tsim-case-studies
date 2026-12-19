# Reproduce Study 00: Correctness, Safety & Timing Fidelity

Three verification levels, from offline archive checks up to live head-to-head runs on physical GPUs. See [WRITEUP.md](WRITEUP.md) for results and [METHODOLOGY.md](METHODOLOGY.md) for protocols.

## Level 1: Offline archive verification (no accounts, ~2 seconds)

From the repository root:

```sh
# Verify every archived receipt digest and its invariants (32/32 exact, rho=1.0 holdout, 3,263-kernel corpus)
python3 00-correctness-and-timing-fidelity/check_archive.py

# Self-test the live claims harness against an in-process wire fixture (no network, no key)
python3 00-correctness-and-timing-fidelity/validate_tsim_claims.py --mock-selftest --all-targets

# Regenerate the figures (requires Python 3.10+ and matplotlib)
python3 -m pip install -r 01-inference-optimization/requirements-modal.txt
python3 00-correctness-and-timing-fidelity/plot_results.py
```

## Level 2: Live TSim on CPU (free API key, ~30–60 seconds, $0 GPU)

Create a key at [sim.theoric.com/keys](https://sim.theoric.com/keys):

```sh
export TSIM_API_KEY="tsim_live_..."
python3 00-correctness-and-timing-fidelity/validate_tsim_claims.py --target nvidia/h200_sxm
python3 00-correctness-and-timing-fidelity/validate_tsim_claims.py --all-targets --output runs/claims_cpu.json
```

The script uses only the Python standard library and runs eight checks per target against `https://api.sim.theoric.com`:

| # | Check | Failure condition |
| :--- | :--- | :--- |
| 0 | Auth & calibrated inventory | H200/B200/B300 not marked `silicon_verified` |
| 1 | Compile CUDA, PTX, Triton; reject invalid CUDA | Missing SHA-256 artifact or silent acceptance of broken code |
| 2 | SHA-256 blob staging & dedup | Digest/size mismatch or missing dedup hit |
| 3 | `exact_bytes` & `allclose` grading | Wrong output accepted or valid output rejected |
| 4 | Bit-identical `NaN` output rejection | `NaN` graded as pass (reward-hacking hole) |
| 5 | Omitted data-dependent buffer guard | Fabricated timing instead of `CONCRETE_INPUTS_REQUIRED` |
| 6 | Conflicting vs. equal-value cross-warp WAW | Missed race or false positive on idempotent writes |
| 7 | Out-of-bounds global write | Silent corruption instead of `memory_fault` |
| 8 | Repeat determinism & stall attribution | Cycle variance > 0 or `float4` failing to cut `long_scoreboard` |

## Level 3: Head-to-head on physical Modal GPUs (~$0.01 per chip)

```sh
python3 -m pip install -r 01-inference-optimization/requirements-modal.txt
modal setup
export TSIM_API_KEY="tsim_live_..."

modal run 00-correctness-and-timing-fidelity/modal_validate_claims.py --chip h200 --dry-run   # plan only, $0
modal run 00-correctness-and-timing-fidelity/modal_validate_claims.py --chip h200
modal run 00-correctness-and-timing-fidelity/modal_validate_claims.py --chip b200 --output runs/claims_b200.json
modal run 00-correctness-and-timing-fidelity/modal_validate_claims.py --chip b300
```

`modal_validate_claims.py` compiles 7 CUDA kernels once through TSim, evaluates them on TSim's CPU simulator, and sends the **exact same SHA-256-locked CUBINs** to one Modal GPU container to check:

1. **Sanitizer parity:** `compute-sanitizer --tool racecheck` (conflicting and equal-value shared-memory WAW) and `--tool memcheck` (global OOB write), verifying verdict agreement with TSim.
2. **4-regime CUPTI timing ladder:** `32 ns` on-device CUPTI with a cold-L2 flush across an FMA chain (ALU latency), a 16-warp shared-memory/barrier kernel, a coalesced `float4` stream (HBM bandwidth), and a strided scalar scan (long-scoreboard latency). Reports TSim vs. GPU `µs`, signed error, top stall cause, and Spearman `ρ`.

Pass `--tsim-only` to run only the CPU half without a Modal account.

## Auditing archived physical receipts

Original and exported SHA-256 digests for all receipts in `receipts/` are recorded in [receipts/release-provenance.json](receipts/release-provenance.json). To re-measure all 57 locked kernels across H200, B200, and B300 directly on Modal silicon, run Study 01's verifier:

```sh
modal run 01-inference-optimization/modal_verify.py --chip all
```
