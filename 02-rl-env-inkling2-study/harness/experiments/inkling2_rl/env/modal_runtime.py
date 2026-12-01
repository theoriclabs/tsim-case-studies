"""Ephemeral Modal Functions at the preregistered Function rate card."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
import json
import os
import time
from uuid import uuid4
import zlib

import modal

from ..config import COMPILER, H200, IMAGE_BUILDER, TSIM, VOLUME_NAME, BudgetExceeded, BudgetLedger, Resources

CUDA = "nvidia/cuda:12.9.1-devel-ubuntu22.04"
TORCH = "pytorch/pytorch:2.8.0-cuda12.9-cudnn9-devel"
STARTUP = 20
IMAGE_SETUP_LIMIT = 360
CONTAINER_MARKER = uuid4().hex


@dataclass(frozen=True)
class Worker:
    resources: Resources
    max_containers: int
    chunk: int
    timeout: int
    scaledown: int


class PhysicalInfrastructureError(RuntimeError):
    pass


WORKERS = {
    "nvcc": Worker(COMPILER, 8, 24, 80, 45),
    "h200": Worker(H200, 4, 24, 240, 15),
    "tsim": Worker(TSIM, 16, 4, 120, 20),
    "torch": Worker(H200, 4, 4, 240, 30),
}


def _image(backend, image_id=None):
    if image_id:
        image = modal.Image.from_id(image_id)
    elif backend == "tsim":
        source_dir = os.environ.get("TSIM_SOURCE_DIR")
        if not source_dir:
            raise ValueError("Set TSIM_SOURCE_DIR to the TSim checkout used to build the CPU image")
        repo = Path(source_dir).resolve()
        if not (repo / "Dockerfile").is_file():
            raise ValueError("TSIM_SOURCE_DIR must contain the TSim Dockerfile")
        allowed = {
            "Dockerfile", "lean-toolchain", "lakefile.toml", "lake-manifest.json", "TSim.lean",
            "TSimCore.lean", "TSimEngine.lean", "TSimTargets.lean", "TSimInterfaces.lean",
            "TSimFactory.lean", "TSimFactoryMain.lean", "TSimCore", "TSimEngine",
            "TSimTargets", "TSimFactory", "TSimInterfaces", "scripts",
        }
        image = modal.Image.from_dockerfile(
            repo / "Dockerfile", context_dir=repo, add_python="3.12",
            build_args={"TARGETARCH": "amd64"},
            ignore=lambda path: bool(path.parts) and (
                path.parts[0] not in allowed or
                (path.parts[0] == "scripts" and len(path.parts) > 1
                 and path.parts[1] != "tsim_compiler_worker.py")
            ),
        )
    elif backend == "torch":
        image = modal.Image.from_registry(TORCH)
    else:
        image = modal.Image.from_registry(CUDA, add_python="3.12")
    if not image_id and backend == "tsim":
        # The Dockerfile starts an HTTP service by default. Modal starts the
        # Python worker, which opens the API on loopback with its own state.
        image = image.entrypoint([])
    if not image_id and backend in ("h200", "tsim", "torch"):
        image = image.uv_pip_install("numpy==2.5.5")
    return image.add_local_python_source("experiments.inkling2_rl", "integrations.python_sdk.tsim_client",
                                         ignore=["**/.venv/**", "**/.cache/**", "**/results/**",
                                                 "**/.pytest_cache/**", "**/__pycache__/**"])


def _dispatch(backend, payload):
    jobs = json.loads(zlib.decompress(payload))
    if backend == "nvcc":
        from .compiler_pool import compile_batch as evaluate
    elif backend == "h200":
        from .modal_h200_oracle import evaluate_batch as evaluate
    elif backend == "tsim":
        from .modal_tsim_oracle import evaluate_batch as evaluate
    elif backend == "torch":
        from .torch_baseline import evaluate_batch as evaluate
    else:
        raise ValueError("unknown Modal worker backend")
    result = evaluate(jobs)
    result["container_id"] = os.environ.get("MODAL_TASK_ID") or CONTAINER_MARKER
    return zlib.compress(json.dumps(result, allow_nan=False).encode())


class ModalPool:
    """Reuse one App and its warm worker allocations for each phase."""

    def __init__(self, ledger: BudgetLedger, *, backends, cached_images=None, container_limits=None,
                 h200_queue_grace_s=0, strict_h200_errors=True, experiment_run_id=None, hosted_tsim=None):
        self.ledger = ledger
        self.hosted_tsim = hosted_tsim if "tsim" in backends else None
        self.backends = tuple(b for b in dict.fromkeys(backends) if b != "tsim" or self.hosted_tsim is None)
        self.cached_images = cached_images or {}
        self.limits = {b: WORKERS[b].max_containers for b in self.backends}
        self.limits.update(container_limits or {})
        self.h200_queue_grace_s = h200_queue_grace_s
        self.strict_h200_errors = strict_h200_errors
        self.run_id = uuid4().hex[:12]
        self.experiment_run_id = experiment_run_id or self.run_id
        self.functions = {}
        self.warm_until = {}
        self.stack = None
        self.app_id = None

    async def __aenter__(self):
        self.stack = AsyncExitStack()
        app = modal.App(f"inkling2-{self.ledger.phase}-{self.run_id}",
                        tags={"inkling2_run": self.experiment_run_id, "inkling2_phase": self.ledger.phase})
        volume = (modal.Volume.from_name(VOLUME_NAME, version=2, create_if_missing="torch" in self.backends)
                  if set(self.backends) & {"h200", "tsim", "torch"} else None)
        if self.hosted_tsim is not None:
            self.hosted_tsim.bind_volume(volume.read_only() if volume is not None else
                                         modal.Volume.from_name(VOLUME_NAME, version=2).read_only())
        for backend in self.backends:
            worker = WORKERS[backend]
            resource = worker.resources
            volumes = {}
            if backend in {"h200", "tsim", "torch"}:
                volumes["/expected"] = volume if backend == "torch" else volume.read_only()
            self.functions[backend] = app.function(
                image=_image(backend, self.cached_images.get(backend)),
                name=f"{backend}_batch", include_source=False, volumes=volumes,
                cpu=(resource.cores, resource.cores), memory=(resource.gib * 1024, resource.gib * 1024),
                gpu="H200" if resource.gpus else None, min_containers=0,
                max_containers=self.limits[backend], timeout=worker.timeout,
                startup_timeout=STARTUP, scaledown_window=worker.scaledown,
                retries=0, block_network=True, restrict_modal_access=True,
            )(_dispatch)
        setup_limit = 30 if all(b in self.cached_images for b in self.backends) else IMAGE_SETUP_LIMIT
        setup = self.ledger.reserve("image_setup", IMAGE_BUILDER, setup_limit)
        then = time.monotonic()
        try:
            async with asyncio.timeout(setup_limit):
                await self.stack.enter_async_context(app.run.aio())
                self.app_id = app.app_id
        except BaseException as exc:
            elapsed = time.monotonic() - then
            self.ledger.settle(setup, active_s=elapsed, container_s=elapsed, error=type(exc).__name__)
            await self.stack.aclose()
            self.stack = None
            raise
        elapsed = time.monotonic() - then
        self.ledger.settle(setup, active_s=elapsed, container_s=elapsed)
        return self

    async def __aexit__(self, *exc):
        stack, self.stack = self.stack, None
        return await stack.__aexit__(*exc)

    async def run(self, backend, payload, *, chunk_size=None, time_limit=None):
        from .kernel_rl_env import joined_gather

        if self.stack is not None and backend == "tsim" and self.hosted_tsim is not None:
            return await self.hosted_tsim.run(payload, chunk_size=chunk_size)
        if self.stack is None or backend not in self.functions:
            raise RuntimeError(f"enter ModalPool with the {backend} backend before dispatch")
        worker = WORKERS[backend]
        chunks = chunk_size or worker.chunk
        limit = time_limit if time_limit is not None else worker.timeout
        if not 1 <= limit <= worker.timeout or chunks < 1:
            raise ValueError("invalid worker time or batch limit")
        function = self.functions[backend]
        if limit != worker.timeout:
            function = function.with_options(timeout=limit)
        maximum = STARTUP + limit + worker.scaledown + 5
        batches = [payload[i:i + chunks] for i in range(0, len(payload), chunks)]
        results = []
        while batches:
            size = min(len(batches), self.limits[backend])
            while True:
                try:
                    wave = batches[:size]
                    windows = self.ledger.reserve_wave(
                        backend, worker.resources, maximum, size,
                    )
                    break
                except BudgetExceeded:
                    if size == 1:
                        raise
                    size -= 1
            replies = await joined_gather(*(
                self._invoke(backend, worker, function, batch, reserve, limit)
                for batch, reserve in zip(wave, windows, strict=True)
            ))
            if backend == "h200" and self.h200_queue_grace_s and self.strict_h200_errors:
                for reply in replies:
                    for row in reply["rows"]:
                        if row["status"] == "infra_error":
                            raise PhysicalInfrastructureError(f"Modal H200 wave returned {row.get('error', 'an infrastructure error')}")
            results.extend(replies)
            del batches[:size]
        return results

    async def _invoke(self, backend, worker, function, batch, reservation, time_limit):
        then = time.monotonic()
        queue_grace = self.h200_queue_grace_s if backend == "h200" else 0
        call = None
        try:
            payload = zlib.compress(json.dumps(batch, allow_nan=False).encode())
            async with asyncio.timeout(STARTUP + time_limit + queue_grace):
                if queue_grace:
                    call = await function.spawn.aio(backend, payload)
                    encoded = await call.get.aio()
                else:
                    encoded = await function.remote.aio(backend, payload)
            reply = json.loads(zlib.decompress(encoded))
        except BaseException as exc:
            elapsed = time.monotonic() - then
            label = type(exc).__name__
            known = label == "FunctionTimeoutError"
            self.ledger.settle(reservation, active_s=elapsed,
                               container_s=elapsed + worker.scaledown, error=label, unknown=not known,
                               remaining_dwell_s=worker.scaledown + (0 if known else time_limit))
            if call is not None and not known:
                try:
                    async with asyncio.timeout(5):
                        await call.cancel.aio()
                except Exception:
                    # A missed cancel retains the maximum outstanding window in the ledger.
                    pass
            if isinstance(exc, (KeyboardInterrupt, SystemExit, asyncio.CancelledError)):
                raise
            return {"rows": [{"status": "infra_error", "error": label, "active_s": None, "ima_crash": 0}
                             for _ in batch]}
        finished = time.monotonic()
        until = finished + worker.scaledown
        container = reply.get("container_id")
        credited = 0.0
        if container:
            key = (backend, container)
            credited = max(0.0, min(self.warm_until.get(key, then), until) - then)
            self.warm_until[key] = until
        elapsed = until - then - credited
        if queue_grace:
            # Modal enforces startup and execution separately from scheduling.
            # Bound a successful reply by its worker time plus both allowances.
            elapsed = min(elapsed, STARTUP + min(time_limit, reply["active_s"]) + worker.scaledown + 5)
        self.ledger.settle(reservation, active_s=min(reply["active_s"], elapsed),
                           container_s=elapsed, warm_credit_s=credited,
                           remaining_dwell_s=worker.scaledown)
        return reply
