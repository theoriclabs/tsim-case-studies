"""Preregistered protocol settings and an append-only Modal budget ledger."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_CEILING
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
VOLUME_NAME = "inkling2-expected-outputs"
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
SEED = 42
EFFORT = 0.5
RANK = 32
LR = 4e-5
KL = 0.01
GROUP_SIZE = 8
PROMPTS_PER_STEP = 8
MAX_TOKENS = 3072
SAVE_EVERY = 10
WARMUP = 20
TIMED_LAUNCHES = 100
L2_BYTES = 96 * 1024 * 1024
WATCHDOG = 10
POISON = 0xDEADBEEF
TIMING_CV_LIMIT = 0.10

GPU_RATE = Decimal("0.001261")
CPU_RATE = Decimal("0.0000131")
RAM_RATE = Decimal("0.00000222")
STAGE1_CAP = Decimal("9.0")
PHASE_CAPS = {"phase0": Decimal("3.5"), "phase1": Decimal("6.0")}


SPEEDUP_LOG2_FLOOR = -0.5
SPEEDUP_LOG2_CAP = 8.0


def reward(status: str, speedup: float | None = None) -> float | None:
    if status == "ok":
        if speedup is None or not math.isfinite(speedup) or speedup <= 0:
            raise ValueError("successful timing requires positive finite speedup")
        return 1 + max(SPEEDUP_LOG2_FLOOR, min(SPEEDUP_LOG2_CAP, math.log2(speedup)))
    return {
        "format_error": -1.0, "compile_error": -0.5, "runtime_error": -0.2,
        "timeout": -0.2, "numerical_mismatch": 0.0, "refused": None, "infra_error": None,
    }[status]


def tsim_event_launch_floor_us(baselines: dict, tasks: list[dict], *, max_h200_us: float = 15.0) -> float:
    """Estimate Modal H200 CUDA-event launch overhead strictly from train short baselines (THE-175)."""
    diffs = []
    for task in tasks:
        if task.get("split") != "train":
            continue
        row = baselines.get(task["id"]) or {}
        physical = row.get("baseline_h200_us")
        virtual = row.get("baseline_tsim_us")
        if (isinstance(physical, (int, float)) and isinstance(virtual, (int, float))
                and math.isfinite(physical) and math.isfinite(virtual)
                and 0 < physical < max_h200_us and virtual > 0):
            diffs.append(float(physical) - float(virtual))
    if not diffs:
        return 0.0
    return max(0.0, statistics.median(diffs))


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        file.write(json.dumps(row, allow_nan=False) + "\n")


def lock_json(path: Path, data: dict) -> str:
    payload = (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    digest = hashlib.sha256(payload).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    path.with_suffix(path.suffix + ".sha256").write_text(f"{digest}  {path.name}\n")
    return digest


def load_locked(path: Path) -> tuple[dict, str]:
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if path.with_suffix(path.suffix + ".sha256").read_text().split() != [digest, path.name]:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return json.loads(payload), digest


def progress(message: str, *, filename="stage1_progress.log") -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / filename).open("a") as file:
        file.write(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + message + "\n")
    print(message, flush=True)


@contextmanager
def tinker_run_lock():
    path = ROOT / ".cache" / "tinker_run.lock"
    path.parent.mkdir(exist_ok=True)
    with path.open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("another Inkling experiment is using Tinker") from None
        yield


@dataclass(frozen=True)
class Resources:
    gpus: int
    cores: int
    gib: int

    @property
    def rate(self) -> Decimal:
        return self.gpus * GPU_RATE + self.cores * CPU_RATE + self.gib * RAM_RATE


H200 = Resources(1, 4, 16)
TSIM = Resources(0, 4, 8)
COMPILER = Resources(0, 2, 2)
IMAGE_BUILDER = Resources(0, 16, 16)


class BudgetExceeded(RuntimeError):
    pass


class BudgetLedger:
    """Reserve maximum container lifetime before dispatch, retaining uncertain charges."""

    def __init__(self, path: Path, cap: Decimal | float, phase: str):
        self.path = path
        self.cap = Decimal(str(cap))
        self.phase = phase
        self.stage1 = phase in PHASE_CAPS
        if not self.cap.is_finite() or self.cap <= 0:
            raise ValueError("budget must be positive and finite")
        if self.stage1 and self.cap > PHASE_CAPS[phase]:
            raise ValueError("phase cap exceeds the Stage 1 authorization")

    @contextmanager
    def _transaction(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+") as file:
            fcntl.flock(file, fcntl.LOCK_EX)
            file.seek(0)
            yield file, [json.loads(line) for line in file]

    @staticmethod
    def _liabilities(rows: list[dict]) -> dict:
        entries = {}
        for row in rows:
            if row["event"] == "provider_usage":
                entries = {k: v for k, v in entries.items()
                           if v["phase"] != row["phase"] or (
                               v["event"] != "provider_usage" and (
                                   v.get("covered_through", v["time"]) > row["through"]
                                   or (row.get("open_app") and v["event"] == "reserve")
                               )
                           )}
            entries[row["id"]] = row
        return entries

    @staticmethod
    def _sum(entries, phase=None):
        return sum((Decimal(r["usd"]) for r in entries if phase in (None, r["phase"])), Decimal(0))

    def _phase_liability(self, entries):
        rows = [r for r in entries if r["phase"] == self.phase]
        if self.phase != "modal_h200":
            return self._sum(rows)
        # Hourly usage covers older calls. Buffer measured settlements and keep
        # the full dispatch window for outstanding calls and errors.
        covered = provider_floor = recent_settled_buffer = pending = Decimal(0)
        for row in rows:
            if row["event"] == "provider_usage":
                covered += Decimal(row["usd"])
                provider_floor = max(provider_floor, Decimal(row["observed_usd"]))
            elif row["event"] == "settle" and not row.get("unknown", False):
                recent_settled_buffer += Decimal("1.15") * Decimal(row["usd"])
            else:
                pending += Decimal(row.get("reserved_usd", row["usd"]))
        commitments = covered + recent_settled_buffer + pending
        return max(commitments, provider_floor + recent_settled_buffer + pending)

    def totals(self) -> dict:
        with self._transaction() as (_, rows):
            entries = self._liabilities(rows).values()
            return {
                "phase_liability_usd": str(self._phase_liability(entries)),
                "phase_metered_usd": str(self._sum(
                    (r for r in entries if r["event"] in {"settle", "settle_error", "provider_usage"}), self.phase)),
                "stage_liability_usd": str(self._sum(r for r in entries if r["phase"] in PHASE_CAPS)),
                "stage_metered_usd": str(self._sum(
                    r for r in entries if r["phase"] in PHASE_CAPS and r["event"] in {"settle", "settle_error", "provider_usage"})),
                "unsettled": sum(r["event"] == "reserve" for r in entries if r["phase"] == self.phase),
            }

    @staticmethod
    def _write(file, row):
        file.write(json.dumps(row, allow_nan=False) + "\n")
        file.flush()
        os.fsync(file.fileno())

    def reserve(self, operation: str, resources: Resources, max_seconds: int) -> str:
        return self.reserve_wave(operation, resources, max_seconds, 1)[0]

    def reserve_wave(self, operation: str, resources: Resources, max_seconds: int, count: int) -> list[str]:
        if max_seconds <= 0 or count <= 0:
            raise ValueError("positive container lifetime and count required")
        reservations = [uuid4().hex for _ in range(count)]
        usd = resources.rate * max_seconds
        with self._transaction() as (file, rows):
            entries = self._liabilities(rows).values()
            if self._phase_liability(entries) + usd * count >= self.cap * Decimal("0.97"):
                raise BudgetExceeded(f"{self.phase} would reach 97% of its budget")
            if self.stage1 and self._sum(r for r in entries if r["phase"] in PHASE_CAPS) + usd * count >= STAGE1_CAP * Decimal("0.97"):
                raise BudgetExceeded("Stage 1 would reach 97% of its budget")
            for reservation in reservations:
                self._write(file, {
                    "event": "reserve", "id": reservation, "phase": self.phase,
                    "operation": operation, "resources": asdict(resources), "max_seconds": max_seconds,
                    "usd": str(usd), "time": time.time(),
                })
        return reservations

    def anchor_provider_usage(self, snapshot: dict) -> None:
        """Replace covered Stage 1 reservations with usage from stopped apps."""
        from datetime import datetime

        if (snapshot.get("status") != "provider_snapshot" or snapshot.get("active_apps")
                or snapshot.get("apps_without_usage_rows")):
            raise ValueError("provider receipt has incomplete usage")
        through = datetime.fromisoformat(snapshot["observed_at"]).timestamp()
        with self._transaction() as (file, rows):
            for phase, amount in snapshot["phase_usd"].items():
                key = f"provider-{phase}-{through}"
                if phase in PHASE_CAPS and not any(row["id"] == key for row in rows):
                    self._write(file, {
                        "event": "provider_usage", "id": key, "phase": phase, "usd": str(Decimal(amount)),
                        "through": through, "time": time.time(),
                    })

    def anchor_h200_usage(self, *, through, covered_usd, observed_usd, step):
        if self.phase != "modal_h200" or not 0 <= covered_usd <= observed_usd or through > time.time():
            raise ValueError("invalid H200 provider usage anchor")
        with self._transaction() as (file, rows):
            anchors = [r for r in rows if r["event"] == "provider_usage" and r["phase"] == self.phase]
            if anchors and (through < anchors[-1]["through"] or observed_usd < Decimal(anchors[-1]["observed_usd"])):
                raise ValueError("H200 provider usage regressed")
            self._write(file, {
                "event": "provider_usage", "id": uuid4().hex, "phase": self.phase,
                "usd": str(covered_usd), "observed_usd": str(observed_usd), "through": through,
                "open_app": True, "step": step, "time": time.time(),
            })

    def spend_since(self, started):
        with self._transaction() as (_, rows):
            settled = [r for r in rows if r["phase"] == self.phase and r["time"] >= started
                       and r["event"] in ("settle", "settle_error") and not r["unknown"]]
            active = sum((Decimal(r["active_usd"]) for r in settled), Decimal(0))
            return {"active_usd": str(active), "dwell_usd": str(self._sum(settled) - active)}

    def settle(self, reservation: str, *, active_s: float, container_s: float, error: str | None = None,
               unknown: bool = False, warm_credit_s: float = 0.0, remaining_dwell_s: float = 0.0) -> None:
        if not math.isfinite(container_s) or not math.isfinite(active_s) or not 0 <= active_s <= container_s:
            raise ValueError("invalid container/active durations")
        with self._transaction() as (file, rows):
            entry = self._liabilities(rows)[reservation]
            if entry["event"] != "reserve" or entry["phase"] != self.phase:
                raise ValueError("reservation is already settled or belongs to another phase")
            if unknown:
                container_s = entry["max_seconds"]
            if error:
                container_s = min(entry["max_seconds"], container_s)
                active_s = min(active_s, container_s)
            seconds = Decimal(str(container_s)).quantize(Decimal("0.000000001"), rounding=ROUND_CEILING)
            resources = Resources(**entry["resources"])
            now = time.time()
            self._write(file, {
                **entry, "event": "settle_error" if error else "settle", "time": now,
                "error": error, "unknown": unknown, "warm_credit_s": warm_credit_s,
                "reserved_usd": entry["usd"], "covered_through": now + remaining_dwell_s,
                "active_s": active_s, "dwell_s": container_s - active_s,
                "gpu_s": str(seconds * resources.gpus), "cpu_core_s": str(seconds * resources.cores),
                "mem_gib_s": str(seconds * resources.gib), "usd": str(seconds * resources.rate),
                "active_usd": str(Decimal(str(active_s)) * resources.rate),
                "meter": "orchestrator_container_lifetime_estimate",
            })
            if seconds > entry["max_seconds"]:
                raise BudgetExceeded("metered container lifetime exceeded its reservation")
