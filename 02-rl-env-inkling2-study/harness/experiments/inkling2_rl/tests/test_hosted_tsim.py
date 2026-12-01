"""Regression checks for the self-serve hosted reproduction path."""

import asyncio
import base64
from hashlib import sha256
from urllib.request import Request

import pytest

from ..config import lock_json
from ..env import hosted_tsim
from ..env.cases import cases, inputs
from ..env.expected import output_key
from ..env.modal_runtime import ModalPool
from ..hosted_smoke import smoke


def test_hosted_requires_key_and_https_origin():
    with pytest.raises(ValueError, match="TSIM_API_KEY"):
        hosted_tsim.HostedTSim("https://example.test", "")
    for url in ("http://example.test", "https://x@example.test", "https://example.test/other"):
        with pytest.raises(ValueError, match="HTTPS origin"):
            hosted_tsim.HostedTSim(url, "test-key")
    policy = hosted_tsim.NoRedirects()
    request = Request("https://example.test", headers={"Authorization": "Bearer test-key"})
    assert policy.redirect_request(request, None, 302, "redirect", {}, "https://elsewhere.test") is None


class FakeClient:
    expressions = {
        "correct": b"cubins with correct output",
        "incorrect": b"cubins with incorrect output",
    }

    def __init__(self):
        self.blobs = {}
        self.requests = []

    def readyz(self, *, authenticated):
        assert not authenticated
        return {"status": "ready", "version": "test-version", "targets": [hosted_tsim.TARGET]}

    def get_hardware(self, target):
        assert target == hosted_tsim.TARGET
        return {"target_id": target, "policy": "synthetic test"}

    def compile(self, *, source, **kwargs):
        key = "correct" if "x[i] * 2.0f" in source else "incorrect"
        raw = self.expressions[key]
        ref = self.ensure_blob_bytes(raw)["ref"]
        return {"status": "ok", "blob_ref": ref, "sha256": sha256(raw).hexdigest()}

    def get_blob(self, ref):
        return self.blobs[ref]

    def ensure_blob_bytes(self, raw):
        ref = f"sha256:{sha256(raw).hexdigest()}"
        self.blobs[ref] = raw
        return {"ref": ref}

    def evaluate(self, request, *, retries):
        self.requests.append(request)
        correct = self.blobs[request["artifact"]["blob_ref"]] == self.expressions["correct"]
        return {"cases": [{"status": "ok", "correctness": {"passed": correct},
                           "timing": {"latency_us": 1.5}}]}


def test_hosted_smoke_checks_reward_and_all_cases(monkeypatch):
    api = FakeClient()
    hosted = hosted_tsim.HostedTSim("https://example.test", "test-key")
    monkeypatch.setattr(hosted, "client", lambda: api)
    result = asyncio.run(smoke(hosted))
    assert result["latency_us"] == 1.5
    assert result["correct_reward_at_parity"] == 1.0
    assert result["incorrect_reward"] == 0.0
    assert [c["case"] for c in result["checks"]] == ["seed_0", "seed_1", "seed_2", "boundary"]
    assert len(api.requests) == 5
    for req in api.requests:
        assert req["verification"]["comparator"] == "allclose"
        assert req["protocol"]["cache_state"] == "cold_l2"
        assert all(ref in api.blobs for ref in req["verification"]["expected_outputs"].values())
        assert "test-key" not in str(req)
    assert "test-key" not in str(result)


def test_hosted_dispatch_uses_verified_volume_without_a_modal_simulator(monkeypatch):
    api = FakeClient()
    hosted = hosted_tsim.HostedTSim("https://example.test", "test-key")
    monkeypatch.setattr(hosted, "client", lambda: api)
    task = {"id": "test/train", "split": "train", "dims": {"N": 32},
            "boundary": {"N": 17}, "dim_order": ["N"],
            "buffers": [{"name": "x", "shape": ["N"]}, {"name": "out", "shape": ["N"]}]}
    cubin = api.expressions["correct"]
    candidate = {"binary": {"cubin": base64.b64encode(cubin).decode(), "sha256": sha256(cubin).hexdigest()},
                 "launch": {"grid": [1, 1, 1], "block": [32, 1, 1]}}
    job = {"task": task, "candidate": candidate, "bank_key": "synthetic",
           "manifest_sha256": "manifest", "expected_sha256": {}}

    class MemoryVolume:
        def __init__(self):
            self.data = {}

        def read_file(self, path):
            yield self.data[path]

    volume = MemoryVolume()
    for case, dims, seed in cases(task):
        raw = (inputs(task, dims, seed, job["bank_key"])["x"] * 2).tobytes()
        digest = sha256(raw).hexdigest()
        job["expected_sha256"][case] = digest
        volume.data[(output_key(job, case) / digest).as_posix()] = raw
    hosted.bind_volume(volume)

    pool = ModalPool(None, backends=("tsim", "nvcc"), hosted_tsim=hosted)
    assert pool.backends == ("nvcc",)
    pool.stack = object()  # The hosted branch does not dispatch a Modal Function.
    replies = asyncio.run(pool.run("tsim", [job]))
    assert replies[0]["rows"][0]["status"] == "ok"
    assert replies[0]["readyz"]["mode"] == "hosted"
    # Two byte sequences of the same size still have to match the locked SHA.
    hosted.bind_volume(volume)
    path = next(iter(volume.data))
    volume.data[path] = bytes(len(volume.data[path]))
    [reply] = asyncio.run(pool.run("tsim", [job]))
    assert reply["rows"][0]["status"] == "infra_error"


def test_fresh_preflight_does_not_require_archived_billing(monkeypatch, tmp_path):
    from .. import preflight

    monkeypatch.setattr(preflight, "RESULTS", tmp_path)
    lock_json(tmp_path / "phase0a_tinker_probe.json", {"status": "blocked"})
    assert not asyncio.run(preflight.main_run())
    assert (tmp_path / "phase0_preflight.json").is_file()


def test_final_eval_receipts_are_scoped_to_checkpoint_or_replay(monkeypatch, tmp_path):
    from .. import eval_physical_h200 as evaluator

    monkeypatch.setattr(evaluator, "RESULTS", tmp_path)
    _, digest = evaluator.load_locked(evaluator.MANIFEST)
    lock_json(tmp_path / "phase0_preflight.json", {"status": "blocked", "manifest_sha256": digest})
    audit = tmp_path / "rollouts.jsonl"
    audit.write_text("{}\n")
    assert not asyncio.run(evaluator.run_eval("checkpoint-A"))
    assert not asyncio.run(evaluator.run_eval("checkpoint-B"))
    assert not asyncio.run(evaluator.run_eval(audit_path=audit))
    assert len(list(tmp_path.glob("phase4_checkpoint_*.json"))) == 2
    assert len(list(tmp_path.glob("phase4_goodhart_*.json"))) == 1
