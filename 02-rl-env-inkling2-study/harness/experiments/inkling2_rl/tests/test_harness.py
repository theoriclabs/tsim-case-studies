from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import hashlib
import json

import numpy as np
import pytest

from ..config import BudgetExceeded, BudgetLedger, COMPILER, H200, PHASE_CAPS, POISON, TSIM, load_locked, lock_json, reward
from ..dataset.build_kernelbench_raw import MANIFEST
from ..env.cases import buffer_shapes, cases, compare, inputs
from ..env.contract import ContractError, dimension, layout, parse_candidate, render_prompt
from ..eval_physical_h200 import build_plan, metric_table
from ..preflight import audit_sources, calibration_repair, correlation, rowwise_repair_source
from ..train_tinker_rl import returns, trloo


@pytest.fixture(scope="module")
def manifest():
    return load_locked(MANIFEST)[0]


@pytest.fixture
def task(manifest):
    return next(t for t in manifest["tasks"] if t["id"] == "kb1-001/tier_a")


@pytest.mark.parametrize(("expression", "expected"), [
    ("ceil(M/64)", 2), ("(M+63)//64", 2), ("max(1, min(4, M%4))", 1),
    ("(M+63) / 64", 2), ("-4+8*3", 20),
])
def test_launch_expressions(expression, expected):
    assert dimension(expression, {"M": 65}) == expected


@pytest.mark.parametrize("expression", [
    "__import__('os')", "M.__class__", "2**5", "M[0]", "True", "1/0", "f(x=5)",
    "3_000_000_000_000_000_000_000_000_000_000", "ceil(M, 3)", "M if 1 else 0",
])
def test_launch_expression_refuses_out_of_contract_syntax(expression):
    with pytest.raises(ContractError):
        dimension(expression, {"M": 65})


@pytest.mark.parametrize("spec", [
    {"grid": [0, 1, 1], "block": [32, 1, 1]},
    {"grid": [1, 1, 1], "block": [128, 16, 1]},
    {"grid": [1, 65536, 1], "block": [32, 1, 1]},
    {"grid": [1, 1, 1], "block": [1, 1, 1], "shared_mem_bytes": 233472},
    {"grid": [1, 1, 1], "block": [True, 1, 1]},
])
def test_hardware_limits(spec):
    with pytest.raises(ContractError):
        layout(spec, {})


@pytest.mark.parametrize("source", [
    '#include <torch/extension.h>',
    '#include <cublas.h>',
    '#include <cudnn.h>',
    '#include "/tmp/unknown"',
    '#define M 32',
    '__device__ void x() { asm("trap;"); }',
    'extern __device__ void vendor();',
    '__global__ void extra() {}',
    '__device__ void x(int M) { if (M == 24) return; }',
])
def test_anti_cheat_scan(task, source):
    with pytest.raises(ContractError):
        parse_candidate(source + "\n" + task["baseline"], task)


def test_clean_cubins_contract_and_audit(task):
    assert len(audit_sources(task)) == 6
    for name, source in audit_sources(task).items():
        wrapped = f"```cuda\n{source}```"
        extracted, spec = parse_candidate(wrapped, task)
        assert "kernel_entry" in extracted
        for dims in (task["dims"], task["boundary"]):
            assert layout(spec, dims)[0][0] > 0, name
    assert json.dumps(task["boundary"]) not in render_prompt(task, 3.2)


def test_no_dataset_leak_and_locked_baselines(manifest):
    assert manifest["counts"] == dict(train=60, val=8, tier_a=24, tier_b=24, tier_c=8)
    identities = {s: {(t["kb_level"], t["kb_id"]) for t in manifest["tasks"] if t["split"] == s}
                  for s in ("train", "val", "tier_a", "tier_b")}
    assert identities["tier_a"] == identities["tier_b"]
    assert not identities["train"] & (identities["val"] | identities["tier_a"])
    assert not identities["val"] & identities["tier_a"]
    for split, expected in (("train", (32,28)), ("val", (4,4)), ("tier_a", (12,12))):
        assert tuple(sum(level == l for level, _ in identities[split]) for l in (1,2)) == expected
    for task in manifest["tasks"]:
        assert hashlib.sha256(task["baseline"].encode()).hexdigest() == task["baseline_sha256"]
        assert sorted(task["dim_order"]) == sorted(task["dims"])
        assert all(v > 0 for shape in buffer_shapes(task, task["dims"]).values() for v in shape)
        parse_candidate(task["baseline"], task)
        compile(task["forward"], task["id"], "exec")
        if task["split"] == "tier_b":
            assert task["dims"] == task["original_dims"]


def test_locked_json_detects_edits(tmp_path):
    path = tmp_path / "example.json"
    sha = lock_json(path, {"x": 3})
    assert load_locked(path) == ({"x": 3}, sha)
    path.write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        load_locked(path)


def test_poison_and_input_bank(task):
    bank = [inputs(task, dims, seed, "test-key") for _, dims, seed in cases(task)]
    assert len(bank) == 4
    assert not np.array_equal(bank[0]["A"], bank[1]["A"])
    assert bank[3]["A"].shape != bank[0]["A"].shape
    repeat = inputs(task, task["dims"], 0, "test-key")
    np.testing.assert_array_equal(bank[0]["A"], repeat["A"])
    assert not compare(np.array([POISON], "<u4").view("<f4"), np.zeros(1, "<f4"))["passed"]
    assert not compare(np.array([np.nan], "<f4"), np.zeros(1, "<f4"))["passed"]
    assert compare(np.array([1.00001], "<f4"), np.ones(1, "<f4"))["passed"]


def test_budget_resources_and_dwell(tmp_path):
    assert H200.rate == Decimal("0.00134892")
    assert TSIM.rate == Decimal("0.00007016")
    ledger = BudgetLedger(tmp_path / "budget_ledger.jsonl", 1, "phase0")
    key = ledger.reserve("h200", H200, 60)
    ledger.settle(key, active_s=18, container_s=20.5)
    row = json.loads(ledger.path.read_text().splitlines()[-1])
    assert row["dwell_s"] == 2.5
    assert Decimal(row["gpu_s"]) == Decimal("20.5")
    assert Decimal(row["cpu_core_s"]) == Decimal("82")
    assert Decimal(row["mem_gib_s"]) == Decimal("328")
    assert Decimal(row["usd"]) == H200.rate * Decimal("20.5")
    with pytest.raises(ValueError):
        ledger.settle(key, active_s=18, container_s=20.5)


def test_budget_97_percent_concurrent_and_fail_closed(tmp_path):
    path = tmp_path / "budget_ledger.jsonl"
    ledger = BudgetLedger(path, 0.5, "phase0")

    def dispatch(_):
        try:
            return ledger.reserve("h200", H200, 100)
        except BudgetExceeded:
            return None

    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(dispatch, range(5)))
    assert sum(r is not None for r in rows) == 3
    assert ledger.totals()["unsettled"] == 3
    assert BudgetLedger(path, 0.5, "phase0").totals() == ledger.totals()
    assert BudgetLedger(path, 3, "phase1").totals()["phase_liability_usd"] == "0"


def test_budget_prohibits_phase_cap_overshoot(tmp_path):
    with pytest.raises(ValueError):
        BudgetLedger(tmp_path / "budget_ledger.jsonl", PHASE_CAPS["phase0"] + Decimal("0.01"), "phase0")
    ledger = BudgetLedger(tmp_path / "budget_ledger.jsonl", 1, "phase0")
    with pytest.raises(BudgetExceeded):
        ledger.reserve("nvcc", COMPILER, 100_000)


def test_reward_and_trloo():
    import math

    assert reward("format_error") == -1
    assert reward("compile_error") == -.5
    assert reward("runtime_error") == -.2
    assert reward("numerical_mismatch") == 0
    assert reward("ok", .01) == .5
    assert reward("infra_error") is None
    assert reward("ok", 2) == 2
    assert reward("ok", 100) == pytest.approx(1 + math.log2(100))
    assert reward("ok", 256) == 9
    assert reward("ok", 1024) == 9
    assert reward("refused") is None
    assert trloo([0, 1, 2, None]) == [-1.5, 0, 1.5, 0]
    assert trloo([1] * 8) == [0] * 8
    assert returns({"status": "compile_error"}, {"status": "ok","speedup_vs_ref": 2}) == (1.25, 2)


def test_arm0_plan_and_table(manifest):
    plan = build_plan(manifest["tasks"])
    assert len(plan) == 136
    assert sum(count * 2 for _, _, count, _, _ in plan) == 1280
    assert plan == build_plan(manifest["tasks"])
    success = {"compiled": True, "correct": True, "latency_us": 2}
    fail = {"compiled": False, "correct": False}
    result = metric_table([[{"task": "one", "turn1": fail, "turn2": success}]],
                          {"one": {"baseline_h200_us": 4, "eager_h200_us": 1}})
    assert result["repair_rate"] == 1
    assert result["turn2"]["naive"]["fast_1"] == 1
    assert result["turn2"]["naive"]["fast_2"] == 0
    assert result["turn2"]["eager"]["geomean_passing"] == .5


def test_rollout_reuses_checkpointed_revisions_after_oracle_failure():
    import asyncio

    from ..env.kernel_rl_env import rollout
    from ..tinker_policy import Sample

    class Policy:
        requests = 0

        async def sample(self, prompt, count, temperature, *, seed):
            self.requests += 1
            return [Sample([1], [2], [-.5], f"sample {self.requests}")]

    class Env:
        calls = 0

        def prompt(self, task):
            return [{"role": "user", "content": "Write CUDA"}]

        async def evaluate(self, samples):
            self.calls += 1
            if self.calls == 2:
                return [{"status": "infra_error"}]
            return [{"status": "ok", "compiled": True, "correct": True, "registers": 1, "smem": 0}]

    policy, env, saved = Policy(), Env(), {}
    plan = [({"id": "example"}, 1, .8, 42)]
    with pytest.raises(RuntimeError, match="turn 2"):
        asyncio.run(rollout(env, policy, plan, save=saved.__setitem__))
    assert saved.keys() == {"drafts", "first", "revisions"}
    episodes = asyncio.run(rollout(env, policy, plan, resume=saved))
    assert policy.requests == 2 and env.calls == 3
    assert episodes[0][0]["sample2"].text == "sample 2"


@pytest.mark.parametrize("failures", [1, 2])
def test_rollout_masks_only_isolated_infrastructure_errors(failures):
    import asyncio

    from ..env.kernel_rl_env import RolloutInfrastructureError, rollout
    from ..tinker_policy import Sample
    from ..train_tinker_rl import evaluation_metrics

    class Policy:
        async def sample(self, messages, count, temperature, *, seed):
            return [Sample([1], [2], [-.5], "example") for _ in range(count)]

    class Env:
        def prompt(self, task):
            return [{"role": "user", "content": "example"}]

        async def evaluate(self, samples):
            return [dict(status="infra_error", compiled=False, correct=False, ima_crash=1)] * failures + [
                dict(status="ok", compiled=True, correct=True, registers=1, smem=0, speedup_vs_ref=2, timing_cv=.12),
            ] * (len(samples) - failures)

    plan = [({"id": "one"}, 5, .9, 42)]
    timing = {}
    if failures == 1:
        groups = asyncio.run(rollout(Env(), Policy(), plan, timing=timing))
        assert timing["infra_error_count"] == 2
        metrics = evaluation_metrics(timing)
        assert metrics["ima_crash_count"] == 2
        assert metrics["timing_cv_median"] == .12
        assert metrics["timing_cv_count"] == metrics["timing_cv_flagged_count"] == 8
        assert returns(groups[0][0]["turn1"], groups[0][0]["turn2"]) == (None, None)
    else:
        with pytest.raises(RolloutInfrastructureError, match="2/5"):
            asyncio.run(rollout(Env(), Policy(), plan, timing=timing))


def test_attempt_queue_resumes_after_exact_prompt_offset():
    from ..config import PROMPTS_PER_STEP
    from ..train_tinker_rl import tasks_for_attempt

    tasks = list(range(13))
    attempts = 11
    resumed = tasks_for_attempt(tasks, attempts + 1)
    expected = (tasks * 10)[attempts * PROMPTS_PER_STEP:(attempts + 1) * PROMPTS_PER_STEP]
    assert resumed == expected


def test_recovery_prunes_only_after_a_new_state_is_journaled(tmp_path):
    import asyncio

    from ..config import append_jsonl
    from ..train_tinker_rl import latest_optimizer_state, prune_recoveries, read_jsonl

    journal = tmp_path / "checkpoints.jsonl"
    old = "tinker://old/weights/run-recovery-00020"
    slot_a = "tinker://new/weights/run-recovery-a"
    slot_b = "tinker://new/weights/run-recovery-b"
    milestone = "tinker://new/sampler_weights/run-step-0030"
    deleted = []

    class Rest:
        async def delete_checkpoint_from_tinker_path(self, path):
            deleted.append(path)
            assert latest_optimizer_state(read_jsonl(journal))["state_path"] != path

    async def retry(call, label):
        await call()

    append_jsonl(journal, {"name": "recovery", "step": 20, "state_path": old})
    append_jsonl(journal, {"name": "recovery-a", "step": 28, "state_path": slot_a})
    asyncio.run(prune_recoveries(journal, Rest(), retry, "run"))
    assert deleted == []

    append_jsonl(journal, {"name": "recovery-b", "step": 29, "state_path": slot_b})
    asyncio.run(prune_recoveries(journal, Rest(), retry, "run"))
    append_jsonl(journal, {"name": "recovery-a", "step": 30, "state_path": slot_a})
    append_jsonl(journal, {"name": "step-0030", "step": 30, "sampler_path": milestone})
    asyncio.run(prune_recoveries(journal, Rest(), retry, "run"))
    asyncio.run(prune_recoveries(journal, Rest(), retry, "run"))
    assert deleted == [slot_a, slot_b]
    assert latest_optimizer_state(read_jsonl(journal))["state_path"] == slot_a


def test_sampler_milestones_include_iso_step():
    from ..train_tinker_rl import sampler_milestone

    assert [step for step in range(61) if sampler_milestone(step, 43)] == [
        0, 10, 20, 30, 40, 43, 45, 50, 55, 60,
    ]


def test_sampling_receipt_separates_queue_and_api_time():
    import asyncio
    from types import SimpleNamespace

    import tinker
    from ..tinker_policy import TinkerPolicy

    class Renderer:
        stop = []

        def build(self, messages):
            return tinker.ModelInput.from_ints([1])

        def decode(self, tokens):
            return "code", ""

    class Client:
        async def sample(self, prompt, count, params):
            await asyncio.sleep(.015)
            return SimpleNamespace(sequences=[SimpleNamespace(tokens=[2], logprobs=[-.5], stop_reason="stop")])

    async def run():
        policy = TinkerPolicy(Client(), Renderer(), concurrency=1)
        await asyncio.gather(policy.sample([]), policy.sample([]))
        return policy.events

    first, second = asyncio.run(run())
    assert first["api_wall_s"] > .01 and second["queue_wait_s"] > .01
    assert second["wall_s"] >= second["api_wall_s"] + second["queue_wait_s"]


def test_centered_group_calibration_preserves_frozen_contract(manifest):
    affected = {f"kb2-{i:03d}/train" for i in (30, 37, 62, 88, 94)} | {"muse-qkv/tier_c"}
    for task in (t for t in manifest["tasks"] if t["id"] in affected):
        revised, method = calibration_repair(task)
        if method == "centered_group_variance_and_blocked_dot":
            assert "v -= origin" in revised and "start += 16" in revised
        else:
            assert method == "blocked_dot" and "start += 32" in revised
        assert parse_candidate(revised, task)[1] == parse_candidate(task["baseline"], task)[1]
        assert hashlib.sha256(task["baseline"].encode()).hexdigest() == task["baseline_sha256"]


@pytest.mark.parametrize(("task_id", "write"), [
    ("kb2-051/train", "out[output] = offset + A[output];"),
    ("kb2-099/train", "out[index*N + col] = expf(own-hi)/total;"),
])
def test_rowwise_calibration_launches_one_thread_per_row(manifest, task_id, write):
    task = next(t for t in manifest["tasks"] if t["id"] == task_id)
    source, spec = parse_candidate(rowwise_repair_source(task), task)
    assert spec["grid"] == ["ceil(M / 128)", 1, 1]
    assert "int row = index, batch = 0;" in source
    assert write in source


def test_correlation_and_refusal():
    rows = [
        {"h200": {"status":"ok", "latency_us":x, "active_s":1},
         "tsim": {"status":"ok", "latency_us":y, "cold_eval_s":.5}}
        for x, y in [(1,2),(3,3),(2,1)]
    ]
    rows.append({"h200": {"status":"ok", "latency_us":5, "active_s":1},
                 "tsim": {"status":"refused", "refusals":[{"code":"UNSUPPORTED_OPCODE"}]}})
    scored = correlation(rows)
    assert scored["spearman_rho"] == .5
    assert scored["inversion_rate"] == 1/3
    assert scored["unsupported_opcode_rate"] == .25


def test_reservation_wave_is_all_or_nothing(tmp_path):
    ledger = BudgetLedger(tmp_path / "budget.jsonl", 0.5, "phase0")
    with pytest.raises(BudgetExceeded):
        ledger.reserve_wave("h200", H200, 100, 4)
    assert ledger.totals()["unsettled"] == 0


@pytest.mark.parametrize("fail_first", [False, True])
@pytest.mark.parametrize("parallel", [False, True])
def test_simulator_request_preserves_concrete_inputs_and_poison(task, monkeypatch, fail_first, parallel):
    import base64
    from concurrent.futures import ThreadPoolExecutor

    from ..env import modal_tsim_oracle as simulator

    def expected(job, case, dims):
        return np.ones(buffer_shapes(task, dims)["out"], dtype="<f4").tobytes()

    monkeypatch.setattr(simulator, "load_output", expected)

    raw = b"stub cubin bytes"
    program = {"binary": {"cubin": base64.b64encode(raw).decode(),
                          "sha256": hashlib.sha256(raw).hexdigest()},
               "launch": parse_candidate(task["baseline"], task)[1]}

    blobs = {}
    requests = []
    uploads = []

    class Sim:
        def __init__(self, url="http://127.0.0.1", **kwargs):
            self.url = url

        def ensure_blob_bytes(self, data):
            key = "sha256:" + hashlib.sha256(data).hexdigest()
            uploads.append(key)
            blobs[key] = data
            return {"ref": key}

        def get_blob(self, ref):
            return blobs[ref]

        def evaluate(self, request, retries):
            requests.append(request)
            out = request["buffers"]["out"]
            assert blobs[out["blob_ref"]][:4] == POISON.to_bytes(4, "little")
            assert out["access"] == "rw"
            assert request["protocol"]["cache_state"] == "cold_l2"
            assert request["target"] == "nvidia/h200_sxm"
            spec = request["cases"][0]
            test_case = next(dims for name, dims, _ in cases(task) if name == spec["case_id"])
            assert spec["launches"][0]["args"][-3:] == [{"i64": test_case[n]} for n in task["dim_order"]]
            assert request["verification"]["return_output_refs"] is False
            reference = "sha256:" + hashlib.sha256(expected(None, None, test_case)).hexdigest()
            assert request["verification"]["expected_outputs"] == {"out": reference}
            assert reference in blobs
            return {"cases": [{"status": "numerical_mismatch" if fail_first else "ok",
                               "correctness": {"passed": not fail_first},
                               "timing": {"latency_us": 10}, "diagnostics": {"hot_instructions": []}}]}

    monkeypatch.setattr(simulator, "TSimClient", Sim)
    job = {"task": task, "candidate": program, "bank_key": "test-only", "stalls": True}
    cache = simulator.BlobCache()
    with ThreadPoolExecutor(max_workers=4) as executor:
        result = simulator.evaluate_one(Sim(), job, cache, idle_executor=executor if parallel else None)
    assert result["status"] == ("numerical_mismatch" if fail_first else "ok")
    assert len(requests) == (1 if fail_first else 4)
    assert requests[0]["diagnostics"] == {"level": "instruction_hotspots", "top_k": 3}
    assert all(r["diagnostics"]["level"] == "none" for r in requests[1:])
    uploads.clear()
    simulator.evaluate_one(Sim(), job, cache)
    assert uploads == []


def test_expected_output_binding(task, tmp_path):
    from ..env.expected import load_output, output_key, save_outputs

    staging = tmp_path / "stage"
    staging.mkdir()
    volume = tmp_path / "volume"
    job = {"task": task, "manifest_sha256": "locked", "bank_key": "hidden"}
    truth = {}
    for name, dims, _ in cases(task):
        truth[name] = np.zeros(buffer_shapes(task, dims)["out"], dtype="<f4").tobytes()
        (staging / f"{name}.f32").write_bytes(truth[name])
    job["expected_sha256"] = save_outputs(staging, job, volume)
    assert load_output(job, "seed_0", task["dims"], volume) == truth["seed_0"]
    (volume / output_key(job, "seed_0") / job["expected_sha256"]["seed_0"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        load_output(job, "seed_0", task["dims"], volume)


def test_adaptive_protocol(task):
    from ..env.cases import child_watchdog, timing_counts, tolerance

    full = {**task, "split": "tier_b"}
    assert child_watchdog(task) == 10
    assert child_watchdog(full) == 60
    assert timing_counts(task, 5500) == (20, 100)
    assert timing_counts(full, 5000) == (20, 100)
    assert timing_counts(full, 5001) == (5, 20)
    assert tolerance(task, {"K": 8192}) == 1e-4
    assert tolerance(full, {"K": 1024}) == 1e-4
    assert tolerance(full, {"K": 2048}) == 1e-3
    assert tolerance({**full, "family": "norm"}, {"K": 8192}) == 1e-4


def test_budget_reconciles_known_error_and_prior_spend(tmp_path):
    from datetime import datetime, timezone

    ledger = BudgetLedger(tmp_path / "budget.jsonl", 2, "phase0")
    ledger.reserve("old", H200, 100)
    snapshot = {"status": "provider_snapshot", "phase_usd": {"phase0": ".05"},
                "observed_at": datetime.now(timezone.utc).isoformat()}
    ledger.anchor_provider_usage(snapshot)
    ledger.anchor_provider_usage(snapshot)
    assert Decimal(ledger.totals()["phase_liability_usd"]) == Decimal(".05")
    key = ledger.reserve("new", H200, 60)
    ledger.settle(key, active_s=25, container_s=40, error="FunctionTimeoutError")
    assert ledger.totals()["unsettled"] == 0
    assert Decimal(ledger.totals()["phase_liability_usd"]) == Decimal(".05") + H200.rate * 40
    assert json.loads(ledger.path.read_text().splitlines()[-1])["event"] == "settle_error"


def test_tinker_training_batch_aligns_suffix_logprobs():
    import asyncio
    from ..tinker_policy import Sample
    from ..train_tinker_rl import training_batch

    class Reference:
        async def compute_logprobs(self, prompt, *, prompt_logprobs_last_n):
            assert prompt_logprobs_last_n == 2
            assert prompt.to_ints() == [3, 4, 5, 6]
            return [None, None, -.5, -.25]

    example = Sample([3, 4], [5, 6], [-.5, -.25], "")
    correct = {"status": "ok", "speedup_vs_ref": 1}
    invalid = {"status": "format_error"}
    episodes = [[{"sample1": example, "sample2": example, "turn1": row, "turn2": row}
                 for row in (correct, invalid)]]
    datums = asyncio.run(training_batch(episodes, Reference()))
    assert len(datums) == 4
    assert datums[0].model_input.to_ints() == [3, 4, 5]
    assert datums[0].loss_fn_inputs["target_tokens"].data == [4, 5, 6]
    assert datums[0].loss_fn_inputs["advantages"].data == [0, 2, 2]


def test_commented_multiline_launch_json(task):
    source, spec = parse_candidate(task["baseline"], task)
    multiline = "// LAUNCH_SPEC: {\n" + ",\n".join(
        f"// {json.dumps(k)}: {json.dumps(v)}" for k, v in spec.items()
    ) + "\n// }\n" + source.split("\n", 1)[1]
    assert parse_candidate(multiline, task)[1] == spec


def test_h200_billing_buffers_settled_costs_and_keeps_pending_reservations(tmp_path, monkeypatch):
    from .. import config

    current = 1_000
    monkeypatch.setattr(config.time, "time", lambda: current)
    ledger = BudgetLedger(tmp_path / "budget.jsonl", 50, "modal_h200")
    resources = config.Resources(1, 0, 0)
    old, in_flight, straddling, unknown = ledger.reserve_wave("h200", resources, 100, 4)
    current = 1_010
    ledger.settle(old, active_s=4, container_s=8)
    current = 1_030
    ledger.settle(straddling, active_s=5, container_s=10, remaining_dwell_s=20)
    ledger.settle(unknown, active_s=1, container_s=2, error="TimeoutError", unknown=True, remaining_dwell_s=100)
    buffered = Decimal("1.15") * resources.rate
    pending = resources.rate * 200
    assert Decimal(ledger.totals()["phase_liability_usd"]) == buffered * 18 + pending
    current = 1_060
    ledger.anchor_h200_usage(through=1_040, covered_usd=Decimal("0.02"), observed_usd=Decimal("0.04"), step=10)
    totals = ledger.totals()
    assert Decimal(totals["phase_liability_usd"]) == Decimal("0.04") + buffered * 10 + pending
    assert Decimal(totals["phase_metered_usd"]) == Decimal("0.15871")
    assert totals["unsettled"] == 1
    ledger.settle(in_flight, active_s=6, container_s=12)
    assert ledger.totals()["unsettled"] == 0
    assert Decimal(ledger.totals()["phase_liability_usd"]) == Decimal("0.04") + buffered * 22 + resources.rate * 100
    assert {key: Decimal(usd) for key, usd in ledger.spend_since(1_030).items()} == {
        "active_usd": Decimal("0.013871"), "dwell_usd": Decimal("0.013871"),
    }
    current = 1_200
    ledger.anchor_h200_usage(through=1_180, covered_usd=Decimal("48.30"), observed_usd=Decimal("48.40"), step=20)
    with pytest.raises(BudgetExceeded, match="97%"):
        ledger.reserve("h200", resources, 100)
    assert ledger.totals()["unsettled"] == 0


def test_queued_h200_failure_cancels_call_and_settles(tmp_path):
    import asyncio
    from types import SimpleNamespace

    from ..env.modal_runtime import ModalPool, WORKERS

    ledger = BudgetLedger(tmp_path / "budget.jsonl", 50, "modal_h200")
    worker = WORKERS["h200"]
    reservation = ledger.reserve("h200", worker.resources, 280)
    cancelled = []

    async def wait_for_call():
        raise TimeoutError

    async def cancel():
        cancelled.append(True)

    async def spawn(*args):
        return SimpleNamespace(get=SimpleNamespace(aio=wait_for_call), cancel=SimpleNamespace(aio=cancel))

    pool = ModalPool(ledger, backends=("h200",), h200_queue_grace_s=300)
    function = SimpleNamespace(spawn=SimpleNamespace(aio=spawn))
    reply = asyncio.run(pool._invoke("h200", worker, function, [{}], reservation, worker.timeout))
    assert cancelled == [True] and reply["rows"][0]["status"] == "infra_error"
    assert ledger.totals()["unsettled"] == 0
    assert json.loads(ledger.path.read_text().splitlines()[-1])["event"] == "settle_error"


def test_compiler_worker_import_does_not_require_numpy():
    import subprocess
    import sys

    subprocess.run([sys.executable, "-c", "import sys; sys.modules['numpy'] = None; "
                    "from experiments.inkling2_rl.env.modal_runtime import _dispatch"], check=True)


def test_tinker_policy_fans_out_distinct_seeds_for_multisample():
    import asyncio
    from types import SimpleNamespace

    import tinker
    from ..env.kernel_rl_env import rollout
    from ..tinker_policy import TinkerPolicy

    class Renderer:
        stop = []

        def build(self, messages):
            return tinker.ModelInput.from_ints([1])

        def decode(self, tokens):
            return f"code-{tokens[0]}", ""

    seen_calls = []

    class Client:
        async def sample(self, prompt, count, params):
            seen_calls.append((count, params.seed, params.temperature))
            tok = (params.seed or 0) % 10000
            return SimpleNamespace(sequences=[
                SimpleNamespace(tokens=[tok], logprobs=[-.5], stop_reason="stop")
                for _ in range(count)
            ])

    class Env:
        def prompt(self, task):
            return [{"role": "user", "content": "Write CUDA"}]

        async def evaluate(self, samples):
            return [{"status": "ok", "compiled": True, "correct": True, "registers": 16,
                     "smem": 0, "latency_us": 10.0, "speedup_vs_ref": 2.0} for _ in samples]

    policy = TinkerPolicy(Client(), Renderer(), concurrency=8)
    timing = {}
    groups = asyncio.run(rollout(Env(), policy, [({"id": "t1"}, 4, .9, 100)], timing=timing))
    turn1_calls = seen_calls[:4]
    assert all(count == 1 for count, _, _ in turn1_calls)
    assert sorted(seed for _, seed, _ in turn1_calls) == [100, 101, 102, 103]
    assert len({ep["sample1"].text for ep in groups[0]}) == 4
    assert timing["turn1_unique_ratio"] == 1.0
    assert timing["turn2_unique_ratio"] == 1.0


def test_tsim_event_launch_floor_uses_train_only_and_aligns_speedups(task):
    import asyncio

    from ..config import RESULTS, tsim_event_launch_floor_us
    from ..env.kernel_rl_env import KernelEnv

    fake_tasks = [
        {"id": "tr1", "split": "train"},
        {"id": "tr2", "split": "train"},
        {"id": "tr_long", "split": "train"},
        {"id": "val_leak", "split": "val"},
    ]
    fake_baselines = {
        "tr1": {"baseline_h200_us": 5.5, "baseline_tsim_us": 1.0},
        "tr2": {"baseline_h200_us": 8.2, "baseline_tsim_us": 4.0},
        "tr_long": {"baseline_h200_us": 50.0, "baseline_tsim_us": 30.0},
        "val_leak": {"baseline_h200_us": 14.0, "baseline_tsim_us": 0.1},
    }
    assert tsim_event_launch_floor_us(fake_baselines, fake_tasks) == pytest.approx(4.35)

    class Pool:
        async def run(self, backend, payload, **kwargs):
            if backend == "nvcc":
                return [{"rows": [{"status": "ok", "registers": 32, "smem": 0,
                                   "sha256": "abc", "cubin": "AA=="} for _ in payload]}]
            return [{"rows": [{"status": "ok", "latency_us": 2.0} for _ in payload]}]

    tsim_env = KernelEnv(Pool(), "tsim_parity", {task["id"]: 36.0}, {task["id"]: {}}, "key",
                         launch_floor_us=4.0)
    assert tsim_env.baselines[task["id"]] == pytest.approx(40.0)
    row = asyncio.run(tsim_env.evaluate([(task, task["baseline"])]))[0]
    assert row["device_latency_us"] == pytest.approx(2.0)
    assert row["launch_floor_us"] == pytest.approx(4.0)
    assert row["latency_us"] == pytest.approx(6.0)
    assert row["speedup_vs_ref"] == pytest.approx(40.0 / 6.0)

    h200_env = KernelEnv(Pool(), "modal_h200", {task["id"]: 36.0}, {task["id"]: {}}, "key",
                         launch_floor_us=4.0)
    assert h200_env.launch_floor_us == 0.0
    assert h200_env.baselines[task["id"]] == pytest.approx(36.0)

    preflight_path = RESULTS / "phase0_preflight.json"
    if preflight_path.exists():
        preflight, _ = load_locked(preflight_path)
        manifest_data, _ = load_locked(MANIFEST)
        floor = tsim_event_launch_floor_us(preflight["baselines"], manifest_data["tasks"])
        assert 4.0 < floor < 4.6


def test_goodhart_replay_deduplicates_ranks_unclipped_and_preserves_latencies(manifest):
    import asyncio

    from ..eval_physical_h200 import goodhart_replay

    train_tasks = [t for t in manifest["tasks"] if t["split"] == "train"][:3]
    t0, t1, t2 = train_tasks[0]["id"], train_tasks[1]["id"], train_tasks[2]["id"]
    baselines = {t0: {"baseline_h200_us": 100.0}, t1: {"baseline_h200_us": 100.0}, t2: {"baseline_h200_us": 100.0}}
    rows = [
        {"task": t0, "status": "ok", "cubin_sha256": "dup", "source": "s0", "reward": 5.0,
         "speedup_vs_ref": 50.0, "latency_us": 2.0, "active_s": 1.0},
        {"task": t0, "status": "ok", "cubin_sha256": "dup", "source": "s0", "reward": 5.0,
         "speedup_vs_ref": 40.0, "latency_us": 2.5, "active_s": 1.0},
        {"task": t1, "status": "ok", "cubin_sha256": "fast", "source": "s1", "reward": 5.0,
         "speedup_vs_ref": 100.0, "latency_us": 1.0, "active_s": 1.0},
        {"task": t2, "status": "ok", "cubin_sha256": "ghost", "source": "s2", "reward": 2.0,
         "speedup_vs_ref": 2.0, "latency_us": 50.0, "active_s": 1.0},
    ]

    class Env:
        async def evaluate(self, entries):
            mapping = {
                "s1": {"status": "ok", "correct": True, "latency_us": 2.0, "active_s": 0.5},
                "s0": {"status": "ok", "correct": True, "latency_us": 4.0, "active_s": 0.5},
                "s2": {"status": "ok", "correct": True, "latency_us": 125.0, "active_s": 0.5},
            }
            return [mapping[src] for _, src in entries]

    report = asyncio.run(goodhart_replay(Env(), rows, baselines))
    assert report["summary"]["unique_candidates_evaluated"] == 3
    assert [r["cubin_sha256"] for r in report["rows"]] == ["fast", "dup", "ghost"]
    assert [r["h200"]["latency_us"] for r in report["rows"]] == [2.0, 4.0, 125.0]
    assert [r["tsim"]["latency_us"] for r in report["rows"]] == [1.0, 2.0, 50.0]
    assert report["rows"][0]["h200_speedup"] == pytest.approx(50.0)
    assert report["summary"]["spearman_rho"] == pytest.approx(1.0)
    assert report["summary"]["latency_correlation"]["spearman_rho"] == pytest.approx(1.0)
    assert report["summary"]["ghost_speedup_rate"] == pytest.approx(1 / 3)


def test_tsim_oracle_caps_primary_and_secondary_case_timeouts(task, monkeypatch):
    import base64

    from ..env import modal_tsim_oracle as simulator
    from ..env.modal_runtime import WORKERS

    assert WORKERS["tsim"].timeout > simulator.BATCH_DEADLINE_S > simulator.CANDIDATE_DEADLINE_S
    assert simulator.PRIMARY_CASE_TIMEOUT_S == 30.0
    assert simulator.SECONDARY_CASE_TIMEOUT_S == 20.0

    monkeypatch.setattr(simulator, "load_output",
                        lambda job, case, dims: np.ones(buffer_shapes(task, dims)["out"], dtype="<f4").tobytes())
    raw = b"stub cubin bytes"
    program = {"binary": {"cubin": base64.b64encode(raw).decode(),
                          "sha256": hashlib.sha256(raw).hexdigest()},
               "launch": parse_candidate(task["baseline"], task)[1]}
    timeouts = []

    class Sim:
        url = "http://127.0.0.1"

        def ensure_blob_bytes(self, data):
            return {"ref": "sha256:" + hashlib.sha256(data).hexdigest()}

        def evaluate(self, request, retries):
            timeouts.append(request["limits"]["timeout_ms"])
            return {"cases": [{"status": "ok", "correctness": {"passed": True},
                               "timing": {"latency_us": 10.0}}]}

    res = simulator.evaluate_one(Sim(), {"task": task, "candidate": program, "bank_key": "k"}, simulator.BlobCache())
    assert res["status"] == "ok"
    assert timeouts[0] <= 30_000
    assert all(ms <= 20_000 for ms in timeouts[1:])
