"""Lightweight Seam 2 Python client for TSim (`lake exe tsim-cli` or direct HTTP).

Consumer-agnostic helper shared by external Seam 1 adapters (auto-research
harnesses, RL rollout environments, and standalone benchmark scripts). Uses
Python stdlib only (zero CUDA/PyTorch/third-party dependencies).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def sha256_blob_ref(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


class TSimClient:
    """Thin Seam 2 client speaking `tsim-cli` (`hardware`, `blob`, `eval`, `validate`)
    or direct HTTP against a live `tsim-api` server."""

    def __init__(
        self,
        url: str = "http://127.0.0.1:8080",
        tsim_cli: str | None = None,
        transport: str = "auto",
        api_key: str | None = None,
        timeout: float = 180.0,
        opener: urllib.request.OpenerDirector | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout
        self._open = opener.open if opener is not None else urllib.request.urlopen
        self.tsim_cli = tsim_cli or os.environ.get("TSIM_CLI", "tsim-cli")
        if transport == "auto":
            has_cli = os.path.isfile(self.tsim_cli) and os.access(self.tsim_cli, os.X_OK)
            if not has_cli:
                has_cli = shutil.which(self.tsim_cli) is not None
            self.transport = "cli" if has_cli else "http"
        else:
            self.transport = transport
        key = api_key if api_key is not None else os.environ.get("TSIM_API_KEY")
        self.api_key = key if key else None

    def healthz(self) -> dict[str, Any]:
        with self._open(f"{self.url}/healthz", timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def readyz(self, authenticated: bool = True) -> dict[str, Any]:
        hdrs = self._auth_headers() if authenticated else {}
        req = urllib.request.Request(f"{self.url}/readyz", headers=hdrs)
        with self._open(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def whoami(self) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.url}/v2/auth/whoami", headers=self._auth_headers())
        with self._open(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _auth_headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        hdrs = dict(extra or {})
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        return hdrs

    def _cli_env(self) -> dict[str, str]:
        env = dict(os.environ)
        if self.api_key:
            env["TSIM_API_KEY"] = self.api_key
        return env

    def _run_cli(self, args: list[str], stdin_bytes: bytes | None = None) -> bytes:
        proc = subprocess.run(
            [self.tsim_cli, *args],
            input=stdin_bytes,
            capture_output=True,
            check=False,
            env=self._cli_env(),
            timeout=self.timeout,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            out = proc.stdout.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"tsim-cli {' '.join(args)} failed (exit {proc.returncode}): {err or out}")
        return proc.stdout

    def list_hardware(self) -> dict[str, Any]:
        if self.transport == "http":
            req = urllib.request.Request(f"{self.url}/v2/hardware", headers=self._auth_headers())
            with self._open(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        out = self._run_cli(["hardware", "--url", self.url])
        return json.loads(out.decode("utf-8"))

    def get_hardware(self, target: str) -> dict[str, Any]:
        if self.transport == "http":
            req = urllib.request.Request(f"{self.url}/v2/hardware/{target}", headers=self._auth_headers())
            with self._open(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        out = self._run_cli(["hardware", "--url", self.url, "--target", target])
        return json.loads(out.decode("utf-8"))

    def has_blob(self, blob_ref: str) -> bool:
        if self.transport == "http":
            req = urllib.request.Request(
                f"{self.url}/v2/blobs/{blob_ref}",
                headers=self._auth_headers(),
                method="HEAD",
            )
            try:
                with self._open(req, timeout=self.timeout) as resp:
                    return resp.status == 200
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    return False
                raise
        out = self._run_cli(["blob", "has", "--url", self.url, "--ref", blob_ref])
        return bool(json.loads(out.decode("utf-8"))["exists"])

    def ensure_blob_bytes(self, data: bytes) -> dict[str, Any]:
        """Upload raw bytes only if absent (content-addressed SHA-256 dedupe)."""
        if self.transport == "http":
            ref = sha256_blob_ref(data)
            if self.has_blob(ref):
                return {"ref": ref, "size_bytes": len(data), "created": False}
            req = urllib.request.Request(
                f"{self.url}/v2/blobs",
                data=data,
                headers=self._auth_headers({"Content-Type": "application/octet-stream"}),
                method="POST",
            )
            with self._open(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))

        with tempfile.NamedTemporaryFile("wb", suffix=".bin", delete=False) as tf:
            tf.write(data)
            tmp_path = tf.name
        try:
            return self.ensure_blob_file(tmp_path)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def ensure_blob_file(self, path: str | Path) -> dict[str, Any]:
        if self.transport == "http":
            return self.ensure_blob_bytes(Path(path).read_bytes())
        out = self._run_cli(["blob", "ensure", "--url", self.url, "--file", str(path)])
        return json.loads(out.decode("utf-8"))

    def get_blob(self, blob_ref: str) -> bytes:
        if self.transport == "http":
            req = urllib.request.Request(f"{self.url}/v2/blobs/{blob_ref}", headers=self._auth_headers())
            with self._open(req, timeout=self.timeout) as resp:
                return resp.read()
        return self._run_cli(["blob", "get", "--url", self.url, "--ref", blob_ref])

    @staticmethod
    def _retry_after_delay(exc: urllib.error.HTTPError, attempt: int) -> float:
        ra = exc.headers.get("Retry-After") if exc.headers else None
        if ra:
            try:
                return max(0.5, min(float(ra), 30.0))
            except ValueError:
                pass
        return min(2.0 * (attempt + 1), 6.0)

    def evaluate(self, request_obj: dict[str, Any], retries: int = 3) -> dict[str, Any]:
        payload = json.dumps(request_obj).encode("utf-8")
        if self.transport == "http":
            last_err: Exception | None = None
            for attempt in range(max(1, retries)):
                req = urllib.request.Request(
                    f"{self.url}/v2/evaluate",
                    data=payload,
                    headers=self._auth_headers({"Content-Type": "application/json"}),
                    method="POST",
                )
                try:
                    with self._open(req, timeout=self.timeout) as resp:
                        return json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as exc:
                    if exc.code == 429 and attempt + 1 < retries:
                        time.sleep(self._retry_after_delay(exc, attempt))
                        last_err = exc
                        continue
                    raise
                except TimeoutError:
                    raise
                except Exception as exc:
                    if "timed out" in str(exc).lower():
                        raise
                    if attempt + 1 < retries:
                        time.sleep(1.5)
                        last_err = exc
                        continue
                    raise
            assert last_err is not None
            raise last_err
        out = self._run_cli(["eval", "--url", self.url, "--request", "-"], stdin_bytes=payload)
        return json.loads(out.decode("utf-8"))

    def compile(
        self,
        *,
        language: str,
        source: str,
        arch: str | None = None,
        target: str | None = None,
        entry: str | None = None,
        flags: list[str] | None = None,
        triton_signature: dict[str, str] | None = None,
        triton_constants: dict[str, Any] | None = None,
        timeout_s: int = 30,
    ) -> dict[str, Any]:
        """Compile CUDA C++, PTX, or Triton source offline on CPU via `POST /v2/compile`."""
        req_obj: dict[str, Any] = {
            "language": language,
            "source": source,
            "timeout_s": timeout_s,
        }
        if arch:
            req_obj["arch"] = arch
        if target:
            req_obj["target"] = target
        if entry:
            req_obj["entry"] = entry
        if flags:
            req_obj["flags"] = list(flags)
        if triton_signature:
            req_obj["triton_signature"] = dict(triton_signature)
        if triton_constants:
            req_obj["triton_constants"] = dict(triton_constants)
        payload = json.dumps(req_obj).encode("utf-8")
        last_err: Exception | None = None
        for attempt in range(4):
            req = urllib.request.Request(
                f"{self.url}/v2/compile",
                data=payload,
                headers=self._auth_headers({"Content-Type": "application/json"}),
                method="POST",
            )
            try:
                with self._open(req, timeout=max(30, timeout_s + 15)) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                if exc.code == 429 and attempt < 3:
                    time.sleep(self._retry_after_delay(exc, attempt))
                    last_err = exc
                    continue
                raise
        assert last_err is not None
        raise last_err

    def validate_request(self, request_obj: dict[str, Any], check_blobs: bool = False) -> dict[str, Any]:
        payload = json.dumps(request_obj).encode("utf-8")
        args = ["validate", "--request", "-"]
        if check_blobs:
            args += ["--url", self.url]
        proc = subprocess.run(
            [self.tsim_cli, *args],
            input=payload,
            capture_output=True,
            check=False,
            env=self._cli_env(),
            timeout=self.timeout,
        )
        return json.loads(proc.stdout.decode("utf-8"))
