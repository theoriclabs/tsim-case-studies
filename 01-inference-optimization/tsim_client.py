"""Canonical Seam 2 Python client for TSim (`lake exe tsim-cli` or direct HTTP).

Single source of truth shared by external Seam 1 adapters (`autokernel`, `muse`,
`autoresearch`, `sim_cuda_capture`), benchmark/load/smoke scripts, and the
`integrations/python_sdk` re-export shim. Uses Python stdlib only (zero CUDA,
PyTorch, or third-party dependencies).
"""

from __future__ import annotations

import ast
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

_SAFE_TRITON_IMPORT_ROOTS = frozenset({
    "triton",
    "triton.language",
    "triton.language.math",
    "triton.language.extra",
    "triton.language.extra.libdevice",
    "triton.language.extra.cuda",
    "triton.language.extra.cuda.libdevice",
    "math",
    "typing",
})


def sha256_blob_ref(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _is_triton_kernel_decorator(dec: ast.AST) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
        return target.attr in {"jit", "autotune", "heuristics"}
    if isinstance(target, ast.Name):
        return target.id == "jit"
    return False


def _is_const_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float, bool, str, type(None)))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Not, ast.Invert)):
        return _is_const_expr(node.operand)
    if isinstance(node, ast.BinOp):
        return _is_const_expr(node.left) and _is_const_expr(node.right)
    if isinstance(node, (ast.Tuple, ast.List)):
        return all(_is_const_expr(e) for e in node.elts)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return not node.attr.startswith("_")
    if isinstance(node, ast.Name):
        return not node.id.startswith("_")
    return False


def extract_triton_source(src: str, entry: str | None = None) -> str:
    """Extract a sandbox-safe Triton module (`triton`/`tl` imports, constants, and
    `@triton.jit`/`@triton.autotune`/`@triton.heuristics` functions) from a full
    AutoKernel/MUSE Python file that may also import `torch` or define host wrappers.

    If `src` contains no Triton-decorated functions or fails syntax parsing, returns
    `src` unchanged so normal validation/error reporting proceeds.
    """
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src

    lines = src.splitlines(keepends=True)

    def _slice_node(node: ast.AST) -> str:
        start = getattr(node, "lineno", 1)
        decs = getattr(node, "decorator_list", None) or []
        if decs:
            start = min(start, min(getattr(d, "lineno", start) for d in decs))
        end = getattr(node, "end_lineno", start)
        return "".join(lines[start - 1 : end]).rstrip()

    kept_imports: list[str] = []
    kept_consts: list[str] = []
    kept_fns: list[tuple[str, str]] = []

    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            safe_aliases = [a for a in stmt.names if a.name in _SAFE_TRITON_IMPORT_ROOTS]
            if len(safe_aliases) == len(stmt.names) and safe_aliases:
                kept_imports.append(_slice_node(stmt))
            else:
                for a in safe_aliases:
                    kept_imports.append(f"import {a.name} as {a.asname}" if a.asname else f"import {a.name}")
        elif isinstance(stmt, ast.ImportFrom):
            mod = stmt.module or ""
            if stmt.level == 0 and mod in _SAFE_TRITON_IMPORT_ROOTS:
                kept_imports.append(_slice_node(stmt))
        elif isinstance(stmt, ast.Assign):
            if _is_const_expr(stmt.value):
                kept_consts.append(_slice_node(stmt))
        elif isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None and _is_const_expr(stmt.value):
                kept_consts.append(_slice_node(stmt))
        elif isinstance(stmt, ast.FunctionDef):
            if stmt.decorator_list and all(_is_triton_kernel_decorator(d) for d in stmt.decorator_list):
                kept_fns.append((stmt.name, _slice_node(stmt)))

    if not kept_fns:
        return src

    parts = [*kept_imports, *kept_consts, *(code for _, code in kept_fns)]
    return "\n\n".join(p for p in parts if p) + "\n"


def _enrich_http_error(exc: urllib.error.HTTPError) -> urllib.error.HTTPError:
    """Attach decoded RFC 9457 problem JSON / error body onto `HTTPError.msg`."""
    try:
        raw = exc.read()
    except Exception:
        raw = b""
    body_text = raw.decode("utf-8", errors="replace").strip() if raw else ""
    detail = body_text[:600]
    if body_text:
        try:
            parsed = json.loads(body_text)
            if isinstance(parsed, dict):
                setattr(exc, "problem", parsed)
                parts = []
                if parsed.get("detail"):
                    parts.append(str(parsed["detail"]))
                elif parsed.get("title"):
                    parts.append(str(parsed["title"]))
                if isinstance(parsed.get("errors"), list) and parsed["errors"]:
                    errs = "; ".join(
                        f"{e.get('loc', '?')}: {e.get('msg', e)}" if isinstance(e, dict) else str(e)
                        for e in parsed["errors"][:5]
                    )
                    parts.append(errs)
                if parts:
                    detail = " | ".join(parts)
        except Exception:
            pass
    if detail:
        exc.msg = f"{exc.msg} ({detail})"
    return exc


class TSimClient:
    """Canonical Seam 2 client speaking `tsim-cli` (`hardware`, `blob`, `eval`, `validate`)
    or direct HTTP against a live `tsim-api` server."""

    def __init__(
        self,
        url: str | None = None,
        tsim_cli: str | None = None,
        transport: str = "auto",
        api_key: str | None = None,
        timeout: float = 180.0,
    ) -> None:
        resolved_url = url or os.environ.get("TSIM_API_URL") or os.environ.get("TSIM_URL") or "https://api.sim.theoric.com"
        self.url = resolved_url.rstrip("/")
        self.timeout = timeout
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

    def request_raw(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        use_auth: bool = True,
        timeout: float | None = None,
    ) -> tuple[int, bytes, dict[str, str], float]:
        """Low-level non-raising HTTP helper returning `(status, body, lower_headers, elapsed_ms)`.

        Used by smoke, load, and baseline scripts that inspect `401`/`429`/`422`
        responses and per-request latency directly without duplicating `urllib.request`.
        """
        hdrs = self._auth_headers(headers) if use_auth else dict(headers or {})
        req = urllib.request.Request(f"{self.url}{path}", data=body, headers=hdrs, method=method)
        eff_timeout = self.timeout if timeout is None else timeout
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                data = resp.read()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                return resp.status, data, {k.lower(): v for k, v in resp.headers.items()}, dt_ms
        except urllib.error.HTTPError as exc:
            data = exc.read()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return exc.code, data, {k.lower(): v for k, v in exc.headers.items()}, dt_ms
        except Exception as exc:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return 0, str(exc).encode("utf-8"), {}, dt_ms

    def healthz(self) -> dict[str, Any]:
        with urllib.request.urlopen(f"{self.url}/healthz", timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def readyz(self, authenticated: bool = True) -> dict[str, Any]:
        hdrs = self._auth_headers() if authenticated else {}
        req = urllib.request.Request(f"{self.url}/readyz", headers=hdrs)
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def whoami(self) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.url}/v2/auth/whoami", headers=self._auth_headers())
        with urllib.request.urlopen(req, timeout=15) as resp:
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

    def _urlopen_bytes(self, req: urllib.request.Request, timeout: float | None = None, retries: int = 3) -> tuple[int, bytes]:
        eff_timeout = self.timeout if timeout is None else timeout
        last_err: Exception | None = None
        for attempt in range(max(1, retries)):
            try:
                with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                    return resp.status, resp.read()
            except urllib.error.HTTPError as exc:
                if exc.code == 429 and attempt + 1 < retries:
                    time.sleep(self._retry_after_delay(exc, attempt))
                    last_err = exc
                    continue
                raise _enrich_http_error(exc) from None
            except TimeoutError:
                raise
            except Exception as exc:
                if "timed out" in str(exc).lower():
                    raise
                if attempt + 1 < retries:
                    time.sleep(1.0)
                    last_err = exc
                    continue
                raise
        assert last_err is not None
        raise last_err

    def list_hardware(self) -> dict[str, Any]:
        if self.transport == "http":
            req = urllib.request.Request(f"{self.url}/v2/hardware", headers=self._auth_headers())
            _, raw = self._urlopen_bytes(req)
            return json.loads(raw.decode("utf-8"))
        out = self._run_cli(["hardware", "--url", self.url])
        return json.loads(out.decode("utf-8"))

    def get_hardware(self, target: str) -> dict[str, Any]:
        if self.transport == "http":
            req = urllib.request.Request(f"{self.url}/v2/hardware/{target}", headers=self._auth_headers())
            _, raw = self._urlopen_bytes(req)
            return json.loads(raw.decode("utf-8"))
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
                status, _ = self._urlopen_bytes(req)
                return status == 200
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
            _, raw = self._urlopen_bytes(req)
            return json.loads(raw.decode("utf-8"))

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
            _, raw = self._urlopen_bytes(req)
            return raw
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
            req = urllib.request.Request(
                f"{self.url}/v2/evaluate",
                data=payload,
                headers=self._auth_headers({"Content-Type": "application/json"}),
                method="POST",
            )
            _, raw = self._urlopen_bytes(req, retries=retries)
            return json.loads(raw.decode("utf-8"))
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
        triton_options: dict[str, int] | None = None,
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
        if triton_options:
            req_obj["triton_options"] = {k: int(v) for k, v in triton_options.items() if v is not None}
        payload = json.dumps(req_obj).encode("utf-8")
        req = urllib.request.Request(
            f"{self.url}/v2/compile",
            data=payload,
            headers=self._auth_headers({"Content-Type": "application/json"}),
            method="POST",
        )
        _, raw = self._urlopen_bytes(req, timeout=max(30.0, float(timeout_s + 15)), retries=4)
        return json.loads(raw.decode("utf-8"))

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
