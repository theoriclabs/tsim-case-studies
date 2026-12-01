"""Use the hosted H200 oracle from the orchestrator with an API key."""

from __future__ import annotations

import asyncio
from functools import lru_cache
from hashlib import sha256
import json
import os
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from integrations.python_sdk.tsim_client import TSimClient

from .expected import load_output
from .kernel_rl_env import joined_gather
from .modal_tsim_oracle import BlobCache, evaluate_one


DEFAULT_URL = "https://api.sim.theoric.com"
TARGET = "nvidia/h200_sxm"
MAX_CONCURRENT_CANDIDATES = 4


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class HostedTSim:
    def __init__(self, url, api_key):
        origin = urlsplit(url)
        if (origin.scheme != "https" or not origin.hostname or origin.username is not None
                or origin.path not in ("", "/") or origin.query or origin.fragment):
            raise ValueError("TSIM_API_URL must be an HTTPS origin without credentials")
        if not api_key or not api_key.strip():
            raise ValueError("Set TSIM_API_KEY to a TSim API key")
        self.url = url.rstrip("/")
        self._api_key = api_key.strip()
        self.cache = BlobCache()
        self.identity = None
        self.workers = 1
        self.output_loader = None

    @classmethod
    def from_env(cls):
        return cls(os.environ.get("TSIM_API_URL") or DEFAULT_URL, os.environ.get("TSIM_API_KEY"))

    def client(self):
        return TSimClient(self.url, transport="http", api_key=self._api_key,
                          timeout=15, opener=build_opener(NoRedirects()))

    async def identify(self):
        if self.identity is None:
            self.identity = await asyncio.to_thread(self._identify)
        return self.identity

    def _identify(self):
        client = self.client()
        try:
            ready = client.readyz(authenticated=False)
            hardware = client.get_hardware(TARGET)
        except HTTPError as exc:
            raise RuntimeError(f"Hosted TSim readiness or authenticated H200 lookup failed (HTTP {exc.code})") from None
        if ready.get("status") != "ready" or TARGET not in ready.get("targets", ()):
            raise RuntimeError("Hosted TSim did not report H200 ready")
        self.workers = min(MAX_CONCURRENT_CANDIDATES, max(1, int(ready.get("max_concurrent_evals", 1))))
        hardware_json = json.dumps(hardware, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return {"mode": "hosted", "url": self.url, "target": TARGET, "version": ready["version"],
                "hardware_sha256": sha256(hardware_json.encode()).hexdigest()}

    def bind_volume(self, volume):
        @lru_cache(maxsize=128)
        def read_bytes(path):
            return b"".join(volume.read_file(path.as_posix()))

        def load(job, case, dims):
            return load_output(job, case, dims, read_bytes=read_bytes)

        self.output_loader = load

    def evaluate(self, job, *, output_loader=None):
        loader = output_loader or self.output_loader
        if loader is None:
            raise RuntimeError("Hosted TSim requires a verified expected-output loader")
        return evaluate_one(self.client(), job, self.cache, output_loader=loader, hosted=True)

    async def run(self, jobs, *, chunk_size=None):
        identity = await self.identify()
        parallel = min(self.workers, chunk_size) if chunk_size is not None else self.workers
        if parallel < 1:
            raise ValueError("Hosted TSim batch size must be positive")
        start = time.monotonic()
        rows = []
        for offset in range(0, len(jobs), parallel):
            wave = jobs[offset:offset + parallel]
            rows.extend(await joined_gather(*(asyncio.to_thread(self.evaluate, job) for job in wave)))
        return [{"rows": rows, "active_s": time.monotonic() - start, "readyz": identity}]
