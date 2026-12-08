# Reproduce Study 00: Correctness, Safety & Timing Fidelity

Three tiers, from zero setup up to running on physical silicon. See [WRITEUP.md](WRITEUP.md) for results and [METHODOLOGY.md](METHODOLOGY.md) for protocols.

## Tier 1: offline (no accounts, ~2 seconds)

From the repository root, with Python 3.12+:

```sh
# Verify every archived receipt digest and its invariants (32/32 exact, rho=1.0 holdout, 3,263 ledger, ...)
python 00-correctness-and-timing-fidelity/check_archive.py

# Self-test the claims harness against an in-process wire fixture (no network, no key)
python 00-correctness-and-timing-fidelity/validate_tsim_claims.py --mock-selftest --all-targets

# Regenerate the figures
python -m pip install -r 01-inference-optimization/requirements-modal.txt
python 00-correctness-and-timing-fidelity/plot_results.py
```

## Tier 2: live TSim on CPU (free API key, ~30–60 seconds, $0 GPU)

Create a key at [sim.theoric.com/keys](https://sim.theoric.com/keys).

```sh
export TSIM_API_KEY="tsim_live_..."
python 00-correctness-and-timing-fidelity/validate_tsim_claims.py --target nvidia/h200_sxm
python 00-correctness-and-timing-fidelity/validate_tsim_claims.py --all-targets --output runs/claims_cpu.json
```

The script uses only the Python standard library. It runs eight checks per target against `https://api.sim.theoric.com`:

| # | Check | What would make it fail |
| :--- | :--- | :--- |
| 0 | Auth and calibrated inventory | H200/B200/B300 not `silicon_verified` |
| 1 | Compile CUDA, PTX, Triton; reject invalid CUDA with a diagnostic | Missing SHA-256 artifact or silent acceptance of bad code |
| 2 | SHA-256 blob staging and dedup | Digest or size mismatch; no dedup hit |
| 3 | `exact_bytes` and `allclose` pass; corrupted reference fails | Wrong output, or corruption accepted |
| 4 | Bit-identical `NaN` output rejected | `NaN` graded as a pass (a reward-hacking hole) |
| 5 | Omitted index buffer → `CONCRETE_INPUTS_REQUIRED` | Fabricated timing for a data-dependent kernel |
| 6 | Conflicting cross-warp WAW faults; equal-value WAW passes | Missed race, or false positive on idempotent writes |
| 7 | OOB global write → `memory_fault` | Silent corruption |
| 8 | Repeat run gives identical cycles; `float4` lowers cycles and the `long_scoreboard` share | Non-determinism or wrong stall attribution |

## Tier 3: head-to-head on physical Modal GPUs (~$0.01 per chip)

```sh
python -m pip install -r 01-inference-optimization/requirements-modal.txt
modal setup
export TSIM_API_KEY="tsim_live_..."

modal run 00-correctness-and-timing-fidelity/modal_validate_claims.py --chip h200 --dry-run   # plan only, $0
modal run 00-correctness-and-timing-fidelity/modal_validate_claims.py --chip h200
modal run 00-correctness-and-timing-fidelity/modal_validate_claims.py --chip b200 --output runs/claims_b200.json
modal run 00-correctness-and-timing-fidelity/modal_validate_claims.py --chip b300
```

`modal_validate_claims.py` compiles 7 CUDA kernels once through TSim, evaluates them on TSim's CPU simulator, and sends the **same SHA-256-locked CUBINs** to one Modal GPU container, which runs:

1. **Sanitizer parity.** `compute-sanitizer --tool racecheck` on a conflicting shared-memory WAW and an equal-value WAW, and `--tool memcheck` on an OOB write. The script reports whether TSim's verdict matches the hardware tool's.
2. **4-regime timing ladder.** 32 ns CUPTI with a cold-L2 flush on an FMA chain (ALU latency), a 16-warp shared-memory/barrier kernel, a coalesced `float4` stream (HBM bandwidth), and a one-thread-per-row scan (long-scoreboard latency). It prints TSim vs. Modal µs, signed error, top TSim stall, and Spearman ρ across regimes. In TSim, the coalesced-stream output is also checked against a CPU reference with `exact_bytes`.

Use `--tsim-only` to run just the CPU half with no Modal account.

## Reproduce the archived physical receipts

The archived receipts in `receipts/` came from the TSim repository's Modal harnesses (`scripts/modal_sass_tprobe.py`, the THE-273 probe sweep, the THE-347 H100 racecheck campaign, and the THE-358 Blackwell capture). They are exported here with provider call IDs and internal URLs removed. Original and public SHA-256 values are mapped in [receipts/release-provenance.json](receipts/release-provenance.json). To audit timing accuracy on locked kernels across H200, B200, and B300 yourself, run Study 01's verifier:

```sh
modal run 01-inference-optimization/modal_verify.py --chip all
```
