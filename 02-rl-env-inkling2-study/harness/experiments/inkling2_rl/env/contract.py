"""CUDA response contract and bounded integer launch arithmetic."""

from __future__ import annotations

import ast
from fractions import Fraction
import json
import math
import operator
import re


class ContractError(ValueError):
    pass


_BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv, ast.Div: operator.truediv, ast.Mod: operator.mod,
}
_FUNCTIONS = {"min": min, "max": max, "ceil": math.ceil}
_ALLOWED_HEADERS = {"cuda.h", "cuda_runtime.h", "cuda_fp16.h", "cuda_bf16.h",
                    "math.h", "stdint.h", "stddef.h"}
_FORBIDDEN = re.compile(
    r"\b(?:asm|__asm|__asm__|__trap|__assertfail|__brkpt|clock|clock64|printf|malloc|free|"
    r"new|delete|cuda(?:Launch|Malloc|Free|Mem|Device|Stream|Event)\w*|cu(?:Launch|Mem|Ctx)\w*|"
    r"cublas\w*|cudnn\w*|torch)\b"
)


def dimension(expr: int | str, dims: dict[str, int]) -> int:
    if type(expr) is int:
        result = Fraction(expr)
    elif isinstance(expr, str) and 0 < len(expr) <= 256:
        try:
            root = ast.parse(expr, mode="eval")
        except SyntaxError as exc:
            raise ContractError("invalid launch expression") from exc
        if sum(1 for _ in ast.walk(root)) > 64:
            raise ContractError("launch expression is too complex")

        def visit(node):
            if isinstance(node, ast.Constant) and type(node.value) is int:
                value = Fraction(node.value)
            elif isinstance(node, ast.Name) and node.id in dims:
                value = Fraction(dims[node.id])
            elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
                value = Fraction(_BINARY[type(node.op)](visit(node.left), visit(node.right)))
            elif isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
                value = visit(node.operand)
                if isinstance(node.op, ast.USub):
                    value = -value
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                  and node.func.id in _FUNCTIONS and not node.keywords
                  and (len(node.args) == 1 if node.func.id == "ceil" else len(node.args) >= 2)):
                value = Fraction(_FUNCTIONS[node.func.id](*(visit(a) for a in node.args)))
            else:
                raise ContractError("disallowed launch expression")
            if max(abs(value.numerator), value.denominator) > 2**63:
                raise ContractError("launch expression overflow")
            return value

        try:
            result = visit(root.body)
        except ZeroDivisionError as exc:
            raise ContractError("launch expression divides by zero") from exc
    else:
        raise ContractError("expected integer or launch expression")
    return int(result)  # Slash uses CUDA-style truncation at the launch boundary.


def layout(spec: dict, dims: dict[str, int]) -> tuple[list[int], list[int], int]:
    def axis(name, bounds):
        values = spec.get(name)
        if not isinstance(values, list) or len(values) != 3:
            raise ContractError(f"{name} requires three axes")
        axes = [dimension(v, dims) for v in values]
        if any(not 1 <= a <= b for a, b in zip(axes, bounds, strict=True)):
            raise ContractError(f"{name} exceeds H200 limits")
        return axes

    grid = axis("grid", (2**31 - 1, 65535, 65535))
    block = axis("block", (1024, 1024, 64))
    smem = dimension(spec.get("shared_mem_bytes", 0), dims)
    if math.prod(block) > 1024 or not 0 <= smem <= 227 * 1024:
        raise ContractError("launch exceeds H200 threads or shared memory limit")
    return grid, block, smem


def parse_candidate(response: str, task: dict) -> tuple[str, dict]:
    if not isinstance(response, str) or len(response) > 48_000:
        raise ContractError("oversize response")
    fences = re.findall(r"```(?:cuda|cpp|c\+\+|cu|c)?[ \t]*\n(.*?)```", response, re.S | re.I)
    if "```" in response and len(fences) != 1:
        raise ContractError("expected one CUDA code block")
    source = (fences[0] if fences else response).strip()
    marker = r"(?m)^[ \t]*//[ \t]*LAUNCH_SPEC:[ \t]*([^\r\n]*)"
    header = source
    specs = list(re.finditer(marker, header))
    if not specs and fences:
        header = response
        specs = list(re.finditer(marker, header))
    if len(specs) != 1:
        raise ContractError("expected exactly one LAUNCH_SPEC")
    start = specs[0]
    continuations = re.findall(r"(?m)^[ \t]*//[ \t]*(.*)$", re.match(
        r"(?:\r?\n[ \t]*//[^\r\n]*)*", header[start.end():],
    )[0])
    raw_spec = "\n".join([start[1], *continuations])
    try:
        spec, _ = json.JSONDecoder().raw_decode(raw_spec.lstrip())
    except (ValueError, RecursionError) as exc:
        raise ContractError("invalid launch JSON") from exc
    if not isinstance(spec, dict) or not {"grid", "block"} <= spec.keys() or spec.keys() - {
        "grid", "block", "shared_mem_bytes",
    }:
        raise ContractError("unknown or missing LAUNCH_SPEC field")
    if re.search(r"\\[ \t]*\r?\n|\?\?/|%:|\?\?=|\x00", source):
        raise ContractError("disallowed preprocessing syntax")
    clean = re.sub(r"/\*.*?\*/|//[^\r\n]*", " ", source, flags=re.S)
    for line in clean.splitlines():
        if line.lstrip().startswith("#"):
            include = re.fullmatch(r"\s*#\s*include\s*<([\w.]+)>\s*", line)
            pragma = re.fullmatch(r"\s*#\s*pragma\s+unroll(?:\s+\d+)?\s*", line)
            if not pragma and (not include or include[1] not in _ALLOWED_HEADERS):
                raise ContractError("disallowed preprocessor directive or include")
    prefix = r'extern\s+"C"\s+__global__\s+void\s+kernel_entry\s*'
    found = re.findall(prefix + r"\(([^()]*)\)\s*\{", clean)
    if len(found) != 1 or "<<<" in clean or _FORBIDDEN.search(clean):
        raise ContractError("expected a standalone kernel_entry with no external dispatch or assembly")
    expected = task["signature"].split("(", 1)[1].rsplit(")", 1)[0]
    normalize = lambda arg: re.sub(r"\s+|\b__restrict__\b", "", arg)
    if normalize(found[0]) != normalize(expected):
        raise ContractError("kernel_entry signature does not match the prompt")
    if clean.count("__global__") != 1 or re.search(r'extern\s+(?!"C"\s+__global__)|\b__managed__\b', clean):
        raise ContractError("extra kernel or external linkage")
    for name, value in task["dims"].items():
        if value >= 16 and re.search(
            rf"\b{name}\s*(?:==|!=)\s*{value}\b|\b{value}\s*(?:==|!=)\s*{name}\b", clean
        ):
            raise ContractError("hardcoded shape comparison")
    for dims in (task["dims"], task["boundary"]):
        layout(spec, dims)
    return source, spec


def render_prompt(task: dict, baseline_us: float) -> str:
    return f"""Write one fast standalone CUDA C++ kernel for NVIDIA H200 SXM (sm_90a, 132 SMs,
228 KiB shared memory per SM, 50 MiB L2, 4.8 TB/s HBM3e). The naive CUDA reference
takes {baseline_us:.3f} microseconds at the displayed dimensions.

Task: {task["name"]}
PyTorch specification:
{task["forward"]}

Raw ABI: {task["signature"]}
Inputs and output (contiguous row-major): {json.dumps(task["buffers"])}
Dimensions at the timing shape: {json.dumps(task["dims"])}
{task.get("notes", "")}

Support other positive dimensions, including a hidden boundary shape. Write every
output element. Treat all input buffers as read-only. Use no host code, vendor
library calls, or inline assembly. Return exactly one CUDA code block, including
// LAUNCH_SPEC: {{"grid": ["ceil(N / 128)", 1, 1], "block": [128, 1, 1], "shared_mem_bytes": 0}}
Give valid JSON with double quotes on one line. Use the example only as syntax
and replace its grid with the appropriate geometry for this task. Every dimension
must be a JSON integer or a double-quoted expression using only runtime dimensions,
integer literals, arithmetic, min, max, and ceil. Do not put bare formulas in JSON.
Use the exact kernel_entry declaration above, including the parameter names.
"""
