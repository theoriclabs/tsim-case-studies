#!/usr/bin/env python3
"""CPU-only (`CUDA_VISIBLE_DEVICES=""`) SimCudaTensor & Launch-Capture Helper for TSim v2.

Captures compiled kernel launches (`.cubin`, `.tsim_cubin`, `.ptx`) + CPU tensor bytes
and submits them to a live `tsim-api` server over Seam 2 HTTP (`/v2/blobs`, `/v2/evaluate`)
with zero GPU driver required. Opaque closed-source vendor library calls (cuBLAS, cuDNN,
cuFFT, FlashInfer host wrappers) are explicitly classified as `UNSUPPORTED_EXECUTION_SCOPE`
rather than silently fabricated.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tsim_client import TSimClient, sha256_blob_ref  # noqa: E402

DTYPE_BYTES: dict[str, int] = {
    "fp16": 2,
    "bf16": 2,
    "fp32": 4,
    "fp64": 8,
    "fp8_e4m3": 1,
    "fp8_e5m2": 1,
    "int8": 1,
    "uint8": 1,
    "int32": 4,
    "int64": 8,
}

OPAQUE_VENDOR_LIBS = frozenset({"cublas", "cublaslt", "cudnn", "cufft", "cusparse", "cusolver", "nccl"})


@dataclass
class SimCudaTensor:
    """CPU-resident simulated device tensor carrying shape, dtype, access mode, and raw bytes."""

    name: str
    shape: list[int]
    dtype: str = "fp32"
    access: str = "rw"
    data: bytes | None = None

    @property
    def numel(self) -> int:
        return math.prod(self.shape) if self.shape else 1

    @property
    def nbytes(self) -> int:
        if self.data is not None:
            return len(self.data)
        if self.dtype not in DTYPE_BYTES:
            raise ValueError(f"unsupported dtype '{self.dtype}'")
        return self.numel * DTYPE_BYTES[self.dtype]

    @classmethod
    def zeros(cls, name: str, shape: list[int], dtype: str = "fp32", access: str = "wo") -> "SimCudaTensor":
        size = (math.prod(shape) if shape else 1) * DTYPE_BYTES[dtype]
        return cls(name=name, shape=list(shape), dtype=dtype, access=access, data=b"\x00" * size)

    @classmethod
    def from_f32(cls, name: str, values: list[float], shape: list[int] | None = None, access: str = "ro") -> "SimCudaTensor":
        raw = struct.pack(f"<{len(values)}f", *values)
        return cls(name=name, shape=list(shape or [len(values)]), dtype="fp32", access=access, data=raw)


@dataclass
class TensorMapArg:
    """By-value 128-byte (or multi-map struct) `CUtensorMap` descriptor argument
    relocated against `base_tensor` (+ optional `byte_offset`) or multi-map `relocs`."""

    descriptor_bytes: bytes
    base_tensor: SimCudaTensor | None = None
    align: int = 64
    byte_offset: int = 0
    relocs: list[tuple[int, SimCudaTensor, int]] | None = None


@dataclass
class CapturedLaunch:
    artifact_bytes: bytes
    artifact_format: str
    entry: str
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    args: list[Any]
    shared_mem_bytes: int = 0
    cluster: tuple[int, int, int] | None = None
    compiler: str = "nvcc"
    compiler_version: str = "12.9"


class UnsupportedVendorCall(RuntimeError):
    """Raised when a trace encounters an opaque closed-source library call."""

    def __init__(self, library: str, op_name: str) -> None:
        self.library = library
        self.op_name = op_name
        self.refusal = {
            "code": "UNSUPPORTED_EXECUTION_SCOPE",
            "detail": f"opaque vendor library call '{library}.{op_name}' has no inspectable cubin/PTX artifact",
            "fallback_hint": "route_to_gpu",
        }
        super().__init__(self.refusal["detail"])


@dataclass
class LaunchCaptureSession:
    """Records one or more CUDA/Triton kernel launches on CPU and submits them to `tsim-api`."""

    target: str = "nvidia/h200_sxm"
    job_id: str = "capture_job"
    launches: list[CapturedLaunch] = field(default_factory=list)
    tensors: dict[str, SimCudaTensor] = field(default_factory=dict)

    def register_tensor(self, tensor: SimCudaTensor) -> SimCudaTensor:
        self.tensors[tensor.name] = tensor
        return tensor

    def record_vendor_call(self, library: str, op_name: str) -> None:
        if library.lower() in OPAQUE_VENDOR_LIBS:
            raise UnsupportedVendorCall(library, op_name)
        raise UnsupportedVendorCall(library, op_name)

    def record_launch(
        self,
        *,
        artifact_bytes: bytes,
        entry: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[Any],
        artifact_format: str = "cubin",
        shared_mem_bytes: int = 0,
        cluster: tuple[int, int, int] | None = None,
        compiler: str = "nvcc",
        compiler_version: str = "12.9",
    ) -> None:
        for arg in args:
            if isinstance(arg, SimCudaTensor):
                self.register_tensor(arg)
            elif isinstance(arg, TensorMapArg):
                if arg.base_tensor is not None:
                    self.register_tensor(arg.base_tensor)
                if arg.relocs:
                    for _, rel_tensor, _ in arg.relocs:
                        self.register_tensor(rel_tensor)
        self.launches.append(
            CapturedLaunch(
                artifact_bytes=artifact_bytes,
                artifact_format=artifact_format,
                entry=entry,
                grid=grid,
                block=block,
                args=list(args),
                shared_mem_bytes=shared_mem_bytes,
                cluster=cluster,
                compiler=compiler,
                compiler_version=compiler_version,
            )
        )

    def _encode_arg(self, arg: Any, stage_blob: Any) -> Any:
        if isinstance(arg, SimCudaTensor):
            return f"buf:{arg.name}"
        if isinstance(arg, TensorMapArg):
            ref = stage_blob(arg.descriptor_bytes)
            tm_obj: dict[str, Any] = {"blob_ref": ref, "align": arg.align}
            if arg.base_tensor is not None:
                tm_obj["base_buf"] = arg.base_tensor.name
            if arg.byte_offset:
                tm_obj["byte_offset"] = arg.byte_offset
            if arg.relocs:
                tm_obj["relocs"] = [
                    {"offset": int(off), "base_buf": t.name, "byte_offset": int(boff)}
                    for off, t, boff in arg.relocs
                ]
            return {"tensor_map": tm_obj}
        if isinstance(arg, bytes):
            ref = stage_blob(arg)
            return {"bytes_ref": ref, "align": 16}
        if isinstance(arg, bool):
            return {"u64": int(arg)}
        if isinstance(arg, int):
            return {"i64": arg} if arg < 0 else {"u64": arg}
        if isinstance(arg, float):
            return {"f32": arg}
        raise TypeError(f"unsupported kernel launch arg type: {type(arg).__name__}")

    def build_eval_request(
        self,
        *,
        client: TSimClient | None = None,
        mode: str = "verify_and_time",
        cache_state: str = "cold_l2",
        replay_count: int = 1,
        comparator: str = "allclose",
        return_output_refs: bool = True,
        expected_outputs: dict[str, bytes] | None = None,
        diag_level: str = "summary",
        timeout_ms: int = 60000,
    ) -> dict[str, Any]:
        if not self.launches:
            raise ValueError("no kernel launches recorded in capture session")

        def stage_blob(raw: bytes) -> str:
            if client is not None:
                return client.ensure_blob_bytes(raw)["ref"]
            return sha256_blob_ref(raw)

        first = self.launches[0]
        first_art_ref = stage_blob(first.artifact_bytes)

        buffers_obj: dict[str, Any] = {}
        for name, t in self.tensors.items():
            spec: dict[str, Any] = {
                "size_bytes": t.nbytes,
                "dtype": t.dtype,
                "shape": t.shape,
                "access": t.access,
            }
            if t.data is not None and t.access != "wo":
                spec["blob_ref"] = stage_blob(t.data)
            buffers_obj[name] = spec

        launch_objs: list[dict[str, Any]] = []
        for idx, l in enumerate(self.launches):
            l_obj: dict[str, Any] = {
                "grid": list(l.grid),
                "block": list(l.block),
                "shared_mem_bytes": l.shared_mem_bytes,
                "args": [self._encode_arg(a, stage_blob) for a in l.args],
            }
            if l.cluster is not None:
                l_obj["cluster"] = list(l.cluster)
            if idx > 0 or l.entry != first.entry or l.artifact_bytes != first.artifact_bytes:
                l_obj["artifact"] = {
                    "format": l.artifact_format,
                    "blob_ref": stage_blob(l.artifact_bytes),
                    "entry": l.entry,
                    "toolchain": {"compiler": l.compiler, "version": l.compiler_version, "flags": []},
                }
            launch_objs.append(l_obj)

        exp_refs = {k: stage_blob(v) for k, v in (expected_outputs or {}).items()}
        req: dict[str, Any] = {
            "job_id": self.job_id,
            "target": self.target,
            "artifact": {
                "format": first.artifact_format,
                "blob_ref": first_art_ref,
                "entry": first.entry,
                "toolchain": {"compiler": first.compiler, "version": first.compiler_version, "flags": []},
            },
            "buffers": buffers_obj,
            "cases": [{"case_id": "captured_0", "launches": launch_objs}],
            "protocol": {"mode": mode, "cache_state": cache_state, "replay_count": replay_count},
            "diagnostics": {"level": diag_level, "top_k": 5},
            "limits": {"timeout_ms": timeout_ms},
        }
        if mode == "verify_and_time":
            req["verification"] = {
                "comparator": comparator,
                "expected_outputs": exp_refs,
                "return_output_refs": return_output_refs,
            }
        return req

    def submit(
        self,
        url: str | None = None,
        api_key: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        api_url = url or os.environ.get("TSIM_API_URL") or os.environ.get("TSIM_URL") or "https://api.sim.theoric.com"
        client = TSimClient(url=api_url, transport="http", api_key=api_key)
        req = self.build_eval_request(client=client, **kwargs)
        return client.evaluate(req)


class TorchLayerCapture:
    """CPU-only multi-launch forward-pass layer capture helper.

    Captures an ordered sequence of LLM layer ops (RMSNorm -> QKV -> RoPE ->
    Attention -> O-proj -> Post-RMSNorm -> GateUp -> SwiGLU -> Down-proj) into a
    single Seam 2 multi-launch `EvalRequest`, compiling any inline CUDA/PTX/Triton
    sources via `POST /v2/compile` and allowing omitted read-only weight tensors
    for payload-free `timing_only` evaluation.
    """

    def __init__(self, target: str = "nvidia/h200_sxm", job_id: str = "llm_layer_capture") -> None:
        self.session = LaunchCaptureSession(target=target, job_id=job_id)

    def add_omitted_weight(self, name: str, shape: list[int], dtype: str = "bf16") -> SimCudaTensor:
        t = SimCudaTensor(name=name, shape=list(shape), dtype=dtype, access="ro", data=None)
        return self.session.register_tensor(t)

    def add_activation(self, name: str, shape: list[int], dtype: str = "bf16", access: str = "rw", data: bytes | None = None) -> SimCudaTensor:
        t = SimCudaTensor(name=name, shape=list(shape), dtype=dtype, access=access, data=data)
        return self.session.register_tensor(t)

    def add_op_cubin(
        self,
        *,
        cubin_bytes: bytes,
        entry: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[Any],
        shared_mem_bytes: int = 0,
        cluster: tuple[int, int, int] | None = None,
    ) -> None:
        self.session.record_launch(
            artifact_bytes=cubin_bytes,
            entry=entry,
            grid=grid,
            block=block,
            args=args,
            artifact_format="cubin",
            shared_mem_bytes=shared_mem_bytes,
            cluster=cluster,
        )

    def add_op_source(
        self,
        *,
        client: TSimClient,
        language: str,
        source: str,
        entry: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int] | None,
        args: list[Any],
        shared_mem_bytes: int = 0,
        flags: list[str] | None = None,
        triton_signature: dict[str, str] | None = None,
        triton_constants: dict[str, Any] | None = None,
        triton_options: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        comp = client.compile(
            language=language,
            source=source,
            target=self.session.target,
            entry=entry,
            flags=flags,
            triton_signature=triton_signature,
            triton_constants=triton_constants,
            triton_options=triton_options,
        )
        if comp.get("status") != "ok":
            raise RuntimeError(f"POST /v2/compile failed for '{entry}': {comp.get('error')}")
        cubin_bytes = client.get_blob(comp["blob_ref"])
        eff_block = block if block is not None else (int(comp.get("num_warps") or 4) * 32, 1, 1)
        eff_smem = shared_mem_bytes or int(comp.get("smem_bytes") or 0)
        self.add_op_cubin(
            cubin_bytes=cubin_bytes,
            entry=comp.get("entry_symbol") or entry,
            grid=grid,
            block=eff_block,
            args=args,
            shared_mem_bytes=eff_smem,
        )
        return comp

    def evaluate(
        self,
        client: TSimClient,
        *,
        mode: str = "timing_only",
        cache_state: str = "cold_l2",
        replay_count: int = 1,
        diag_level: str = "summary",
        timeout_ms: int = 60000,
    ) -> dict[str, Any]:
        req = self.session.build_eval_request(
            client=client,
            mode=mode,
            cache_state=cache_state,
            replay_count=replay_count,
            diag_level=diag_level,
            timeout_ms=timeout_ms,
        )
        return client.evaluate(req)


def _self_test() -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sess = LaunchCaptureSession(target="nvidia/h200_sxm", job_id="sim_cuda_self_test")
    x = SimCudaTensor.from_f32("x", [1.0, 2.0, 3.0, 4.0], access="ro")
    out = SimCudaTensor.zeros("out", [4], dtype="fp32", access="wo")
    tmap = TensorMapArg(descriptor_bytes=b"\x00" * 128, base_tensor=x, align=64, byte_offset=256)
    multi_tmap = TensorMapArg(
        descriptor_bytes=b"\x00" * 384,
        align=64,
        relocs=[(0, x, 0), (128, x, 4096), (256, out, 0)],
    )
    sess.record_launch(
        artifact_bytes=b"TSIM_SASS_V1\n",
        entry="vec_copy",
        grid=(1, 1, 1),
        block=(32, 1, 1),
        args=[x, out, 4, tmap, multi_tmap],
    )
    req = sess.build_eval_request()
    assert req["target"] == "nvidia/h200_sxm"
    assert req["buffers"]["x"]["size_bytes"] == 16
    assert req["cases"][0]["launches"][0]["args"][0] == "buf:x"
    assert req["cases"][0]["launches"][0]["args"][3]["tensor_map"]["byte_offset"] == 256
    assert len(req["cases"][0]["launches"][0]["args"][4]["tensor_map"]["relocs"]) == 3

    try:
        sess.record_vendor_call("cuBLAS", "cublasGemmEx")
        raise AssertionError("expected UnsupportedVendorCall")
    except UnsupportedVendorCall as exc:
        assert exc.refusal["code"] == "UNSUPPORTED_EXECUTION_SCOPE"

    print(json.dumps({"self_test": "ok", "captured_buffers": list(req["buffers"].keys())}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="CPU-only SimCudaTensor launch-capture helper for TSim v2")
    parser.add_argument("--self-test", action="store_true", help="Run offline CPU self-test")
    args = parser.parse_args()
    if args.self_test:
        return _self_test()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
