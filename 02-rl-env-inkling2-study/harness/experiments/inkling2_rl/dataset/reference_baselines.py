"""Curated CUDA-Raw adaptations and paired independent tensor references.

The kernel and tensor expressions are separate implementations of the same
operator. Learned parameters are explicit read-only buffers, including biases.
"""

from __future__ import annotations

import hashlib
import json
import math


ACTIVATIONS = {
    "relu": ("fmaxf(v, 0.f)", "F.relu(v)"),
    "leaky": ("v >= 0 ? v : .01f*v", "F.leaky_relu(v)"),
    "sigmoid": ("1.f/(1.f+expf(-v))", "v.sigmoid()"),
    "tanh": ("tanhf(v)", "v.tanh()"),
    "silu": ("v/(1.f+expf(-v))", "F.silu(v)"),
    "gelu": ("gelu(v)", "F.gelu(v)"),
    "selu": ("1.050700987f*(v > 0 ? v : 1.673263242f*expm1f(v))", "F.selu(v)"),
    "hardsigmoid": ("clamp((v+3.f)/6.f, 0.f, 1.f)", "F.hardsigmoid(v)"),
    "softplus": ("softplus(v)", "F.softplus(v)"),
    "softsign": ("v/(1.f+fabsf(v))", "F.softsign(v)"),
    "elu": ("v >= 0 ? v : expm1f(v)", "F.elu(v)"),
    "hardtanh": ("clamp(v, -1.f, 1.f)", "F.hardtanh(v)"),
    "mish": ("mish(v)", "F.mish(v)"),
    "hardswish": ("v*clamp((v+3.f)/6.f, 0.f, 1.f)", "F.hardswish(v)"),
    "newgelu": ("0.5f*v*(1.f+tanhf(.7978845608f*(v+.044715f*v*v*v)))",
                "F.gelu(v, approximate='tanh')"),
}
CUDA_HELPERS = """#include <math.h>
__device__ float clamp(float a, float lo, float hi) { return fminf(fmaxf(a, lo), hi); }
__device__ float softplus(float a) { return a > 20.f ? a : log1pf(expf(a)); }
__device__ float mish(float a) { return a * tanhf(softplus(a)); }
__device__ float gelu(float a) { return .5f * a * (1.f + erff(a * .7071067811865475f)); }
"""


def recipe(family, full, rl, buffers, work, body, torch_lines, *, helpers="", boundary=None, constraints=""):
    names = list(rl)
    if list(full) != names:
        raise ValueError("runtime dimensions must have identical order")
    if boundary is None:
        boundary = {**rl, names[-1]: rl[names[-1]] + 3}
    return dict(family=family, full=full, rl=rl, boundary=boundary, buffers=buffers, work=work,
                body=body, torch_lines=torch_lines, helpers=helpers, constraints=constraints)


def values(names, numbers):
    return dict(zip(names.split(), numbers, strict=True))


def emit(meta, recipe, split):
    buffers = [{"name": name, "shape": list(shape), "dtype": "fp32", "access": "ro"}
               for name, shape in recipe["buffers"][:-1]]
    buffers.append({"name": "out", "shape": list(recipe["buffers"][-1][1]),
                    "dtype": "fp32", "access": "rw"})
    dims = recipe["full"] if split == "tier_b" else recipe["rl"]
    signature = "extern \"C\" __global__ void kernel_entry(" + ", ".join(
        [f"const float* {b['name']}" for b in buffers[:-1]] + ["float* out"]
        + [f"int {d}" for d in dims]
    ) + ")"
    helpers = recipe.get("full_helpers", recipe["helpers"]) if split == "tier_b" else recipe["helpers"]
    baseline = CUDA_HELPERS + helpers + signature + """ {
    long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= """ + recipe["work"].replace("//", "/") + """) return;
""" + recipe["body"] + "\n}\n"
    spec = {"grid": [f"ceil(({recipe['work']}) / 128)", 1, 1],
            "block": [128, 1, 1], "shared_mem_bytes": 0}
    source = "// LAUNCH_SPEC: " + json.dumps(spec, sort_keys=True) + "\n" + baseline
    dim_unpack = "\n".join(f"    {d} = dims[{d!r}]" for d in dims)
    args = ", ".join(b["name"] for b in buffers[:-1])
    reference = f"def reference({args}, dims):\n{dim_unpack}\n" + "\n".join(
        "    " + line for line in recipe["torch_lines"].splitlines()
    )
    return {
        **meta, "split": split, "family": recipe["family"], "dims": dims, "boundary": recipe["boundary"],
        "original_dims": recipe["full"], "dim_order": list(dims), "buffers": buffers, "signature": signature,
        "forward": reference, "notes": recipe["constraints"], "baseline": source,
        "baseline_sha256": hashlib.sha256(source.encode()).hexdigest(),
    }


def make_task(meta, spec, split):
    return emit({**meta, "id": f"kb{meta['kb_level']}-{meta['kb_id']:03d}/{split}"}, spec, split)


def gemm(full, rl, *, mode="", extra=(), c_expr="v", torch_expr="v", reduce="", group=0, pool=1, before="v", torch_before="z", batchnorm=False, full_reduction_block=0):
    dims = values("M N K", full[:3])
    small = values("M N K", rl[:3])
    transpose_a = mode in ("ta", "tab")
    transpose_b = mode in ("tb", "tab", "linear", "linear_no_bias")
    linear = mode.startswith("linear")
    bias = mode == "linear"
    batch = mode in ("bmm", "tensor3", "tensor4")
    if batch:
        batch_names = "B T" if mode == "tensor4" else "B"
        dims.update(values(batch_names, full[3:]))
        small.update(values(batch_names, rl[3:]))
    prefix = ("B", "T") if mode == "tensor4" else ("B",) if batch else ()
    A = ("K", "M") if transpose_a else (*prefix, "M", "K")
    W = ("N", "K") if transpose_b else (("B",) if mode == "bmm" else ()) + ("K", "N")
    buffers = [("A", A), ("W", W)]
    if bias:
        buffers.append(("bias", ("N",)))
    buffers.extend(extra)
    upper = mode == "upper"
    lower = mode == "lower"
    if linear:
        torch_start = f"z = F.linear(A, W, {'bias' if bias else 'None'})"
    else:
        torch_start = f"z = {'A.mT' if transpose_a else 'A'} @ {'W.mT' if transpose_b else 'W'}"
    if upper or lower:
        tri = "triu" if upper else "tril"
        torch_start += f"\nz = torch.{tri}(z)"
    a = "A[k*M + row]" if transpose_a else "A[(batch*M + row)*K + k]"
    w = "W[col*K + k]" if transpose_b else "W[k*N + col]"
    if mode == "bmm":
        w = "W[(batch*K + k)*N + col]"
    args = "A, W" + (", bias" if bias else "")
    helpers = f"""__device__ float dot(const float* A, const float* W{', const float* bias' if bias else ''},
                     int batch, int row, int col, int M, int N, int K) {{
    float sum = 0.f;
    for (int k = 0; k < K; ++k) sum = fmaf({a}, {w}, sum);
    return sum{'+bias[col]' if bias else ''};
}}
"""
    batch_mult = "*".join(prefix) + "*" if prefix else ""
    call = f"dot({args}, batch, row, col, M, N, K)"
    start = f"""    int col = index % N;
    int row = index / N % M;
    int batch = index / N / M;
    float v = {call};
"""
    expr = c_expr
    output = (*prefix, "M", "N")
    work = f"{batch_mult}M*N"
    torch_out = f"v = z\nreturn {torch_expr}"
    if upper or lower:
        start = start.replace("    float v", f"    if (row {'>' if upper else '<'} col) {{ out[index]=0.f; return; }}\n    float v")
    if reduce in ("sum", "logsumexp", "softmax", "poolsum", "poolmax", "residualmean", "zero"):
        if reduce != "softmax":
            work, output = "M", ("M",)
            start = "    int row = index, batch = 0;\n"
        term = f"float v = {call};"
        transformed = f"{term} float x = {c_expr};"
        if reduce == "sum":
            start += f"    float total = 0.f;\n    for(int col=0; col<N; ++col) {{ {transformed} total += x; }}\n"
            expr, torch_out = "total", f"v = z\nreturn ({torch_expr}).sum(1)"
        elif reduce in ("logsumexp", "softmax"):
            if reduce == "softmax":
                start += f"    float own = {c_expr};\n"
            start += f"""    float hi = -INFINITY;
    for (int col=0; col<N; ++col) {{ {transformed} hi = fmaxf(hi, x); }}
    float total = 0.f;
    for (int col=0; col<N; ++col) {{ {transformed} total += expf(x-hi); }}
"""
            if reduce == "softmax":
                expr, torch_out = "expf(own-hi)/total", f"v = z\nreturn ({torch_expr}).softmax(1)"
            else:
                expr = "gelu(gelu(hi + logf(total)))"
                torch_out = f"v = z\nv = ({torch_expr}).logsumexp(1)\nreturn F.gelu(F.gelu(F.leaky_relu(F.leaky_relu(v))))"
                expr = "gelu(gelu((hi+logf(total)) >= 0 ? (hi+logf(total)) : .0001f*(hi+logf(total))))"
        elif reduce in ("poolsum", "poolmax"):
            maximum = reduce == "poolsum"
            start += f"""    float total = {'0.f' if maximum else '-INFINITY'};
    for(int start=0; start+{pool}<=N; start+={pool}) {{
        float p = {'-INFINITY' if maximum else '0.f'};
        for (int col=start; col<start+{pool}; ++col) {{
            {term}
            {'p = fmaxf(p, v);' if maximum else 'p += v;'}
        }}
        {'total += p;' if maximum else f'total = fmaxf(total, 2.f*gelu(p/{pool}.f));'}
    }}
"""
            expr = ".5f*total" if maximum else "total"
            torch_out = (f"return .5*F.max_pool1d(z[:,None,:], {pool}).sum((1,2))" if maximum
                         else f"return (2*F.gelu(F.avg_pool1d(z[:,None,:], {pool}))).amax((1,2))")
        elif reduce == "residualmean":
            work, output = "M*N", ("M", "N")
            start = f"""    int row = index/N, batch = 0;
    float total = 0.f;
    for(int col=0; col<N; ++col) {{ {transformed} total += x; }}
"""
            expr, torch_out = "gelu(total/N)+A[index]", f"v = z\nreturn F.gelu(({torch_expr}).mean(1,keepdim=True))+A"
        else:
            expr, torch_out = "0.f", "return F.gelu(z.amax(1)-z.amax(1))"
    if group or batchnorm:
        normalizer = str(group) if group else "N"
        region = f"int width=N/{normalizer}, first=(col/width)*width;" if group else "int width=M, first=0;"
        loop = "int col=j;" if group else "int row=j;"
        start += f"""    {region}
    v = {before};
    float mean=0.f, sq=0.f;
    for(int j=first; j<first+width; ++j) {{ {loop} float v={call}; v = {before}; mean += v; sq += v*v; }}
    mean /= width;
    v = (v-mean)*rsqrtf(fmaxf(sq/width-mean*mean,0.f)+1e-5f);
"""
        norm = f"F.group_norm({torch_before}, {group})" if group else f"F.batch_norm({torch_before}, None, None, training=True)"
        torch_out = f"v = {norm}\nreturn {torch_expr}"
    boundary = {**small, "M": small["M"] + 3}
    if mode in ("upper", "lower", "symmetric"):
        boundary = {**small, "M": small["M"] + 3, "N": small["N"] + 3, "K": small["K"] + 3}
    if reduce == "sum" and torch_expr in ("v.sigmoid()", "v*.75"):
        output = ("M", "1")
        torch_out = torch_out.replace(".sum(1)", ".sum(1, keepdim=True)")
    if reduce in ("zero", "logsumexp"):
        output = ("M", "1")
        torch_out = torch_out.replace("z.amax(1)", "z.amax(1, keepdim=True)").replace(".logsumexp(1)", ".logsumexp(1, keepdim=True)")
    result = recipe("fused" if linear or extra or reduce else "matmul", dims, small,
                    [*buffers, ("out", output)], work, start + f"    out[index] = {expr};",
                    torch_start + "\n" + torch_out, helpers=helpers, boundary=boundary)
    if full_reduction_block:
        # Bounded FP32 subtotals reduce cancellation error in the full-size dot
        # while retaining one scalar output per thread.
        grouped = f"""    for (int first = 0; first < K; first += {full_reduction_block}) {{
        float partial = 0.f;
        for (int k = first; k < K && k < first + {full_reduction_block}; ++k) {{
            partial = fmaf({a}, {w}, partial);
        }}
        sum += partial;
    }}"""
        result["full_helpers"] = helpers.replace(f"    for (int k = 0; k < K; ++k) sum = fmaf({a}, {w}, sum);", grouped)
    return result


def unary(full, small, op, *, rank4=False):
    names = "B C H W" if rank4 else "M D"
    dims, rl = values(names, full), values(names, small)
    shape = tuple(names.split())
    c_op, ref = ACTIVATIONS[op]
    return recipe("elementwise", dims, rl, [("X", shape), ("out", shape)], "*".join(shape),
                  f"    float v = X[index];\n    out[index] = {c_op};", f"v = X\nreturn {ref}")


def axis_op(full, small, operation, *, layout="row", reduce_output=False):
    names = {"row": "M D", "middle": "B D W", "channel": "B D H W",
             "layer": "B C H W", "group": "B C H W G"}[layout]
    dims, rl = values(names, full), values(names, small)
    if layout == "middle":
        shape, output = ("B", "D", "W"), ("B", "W")
        stride, width, origin = "W", "D", "(index/W)*D*W+index%W"
    elif layout == "channel":
        shape = output = ("B", "D", "H", "W")
        stride, width, origin = "H*W", "D", "(index/(D*H*W))*D*H*W+index%(H*W)"
    elif layout == "layer":
        shape = output = ("B", "C", "H", "W")
        stride, width, origin = "1", "C*H*W", "index/(C*H*W)*(C*H*W)"
    elif layout == "group":
        shape = output = ("B", "C", "H", "W")
        stride, width, origin = "1", "C/G*H*W", "index/(C/G*H*W)*(C/G*H*W)"
    else:
        shape, output = ("M", "D"), ("M",) if reduce_output else ("M", "D")
        stride, width, origin = "1", "D", "index*D" if reduce_output else "index/D*D"
    body = f"""    long long start = {origin};
    int count = {width}, stride = {stride};
    float total = 0.f, sq = 0.f, hi = -INFINITY;
    for (int j=0; j<count; ++j) {{
        float x = X[start+(long long)j*stride];
        total += x;
        sq += x*x;
        hi = fmaxf(hi, x);
    }}
"""
    mapping = {
        "sum": ("total", "X.sum(dim=1,keepdim=True)"),
        "mean": ("total/count", "X.mean(dim=1)"),
        "max": ("hi", "X.amax(dim=1)"),
        "rms": ("X[index]*rsqrtf(sq/count+1e-5f)", "X*torch.rsqrt(X.square().mean(1,keepdim=True)+1e-5)"),
        "l2": ("X[index]*rsqrtf(sq)", "X / X.norm(p=2, dim=1, keepdim=True)"),
        "layer": ("(X[index]-total/count)*rsqrtf(fmaxf(sq/count-(total/count)*(total/count),0.f)+1e-5f)",
                  "F.layer_norm(X, X.shape[1:])"),
        "group": ("(X[index]-total/count)*rsqrtf(fmaxf(sq/count-(total/count)*(total/count),0.f)+1e-5f)",
                  "F.group_norm(X, G)"),
        "l1": ("X[index]*count/total", "X / X.abs().mean(1, keepdim=True)"),
        "softmax": ("expf(X[index]-hi)/total", "X.softmax(1)"),
        "logsoftmax": ("X[index]-hi-logf(total)", "X.log_softmax(1)"),
    }
    if operation == "l1":
        body = body.replace("total += x", "total += fabsf(x)")
    if operation in ("softmax", "logsoftmax"):
        body += "    total=0.f; for(int j=0; j<count; ++j) total += expf(X[start+(long long)j*stride]-hi);\n"
    expr, ref = mapping[operation]
    count = "*".join(output)
    if layout == "middle" and operation == "sum":
        output = ("B", "1", "W")
    boundary = {**rl, ("H" if layout == "group" else names.split()[-1]):
                rl["H" if layout == "group" else names.split()[-1]] + 3}
    return recipe("reduction" if reduce_output else "norm", dims, rl, [("X", shape), ("out", output)],
                  count, body + f"    out[index] = {expr};", f"return {ref}", boundary=boundary)


def pool(full, small, *, size, stride, pad=0, dilation=1, average=False):
    rank = len(full) - 2
    dims = values("B C W" if rank == 1 else "B C H W", full)
    rl = values("B C W" if rank == 1 else "B C H W", small)
    fmt = f"(Z+{2*pad}-{dilation*(size-1)+1})//{stride}+1"
    ow, oh = fmt.replace("Z", "W"), fmt.replace("Z", "H") if rank == 2 else "1"
    start = f"""    int OW = {ow.replace('//', '/')}, OH = {oh.replace('//', '/')};
    int col = index % OW, row = index / OW % OH, plane = index / OW / OH;
    float v = {'0.f' if average else '-INFINITY'};
    for (int y=0; y<{size if rank==2 else 1}; ++y) {{
        int h = {'row*'+str(stride)+'-'+str(pad)+'+y*'+str(dilation) if rank==2 else '0'};
        if (h < 0 || h >= {'H' if rank == 2 else '1'}) continue;
        for (int x=0; x<{size}; ++x) {{
            int w = col*{stride}-{pad}+x*{dilation};
            if (w < 0 || w >= W) continue;
            float a = X[(plane*{'H' if rank == 2 else '1'}+h)*W+w];
            {'v += a;' if average else 'v = fmaxf(v, a);'}
        }}
    }}
    out[index] = {'v/' + str(size**rank) + '.f' if average else 'v'};"""
    ref = f"return F.{'avg' if average else 'max'}_pool{rank}d(X, {size}, {stride}, {pad}"
    ref += ")" if average else f", {dilation})"
    spatial = ("H", "W") if rank == 2 else ("W",)
    output = (oh, ow) if rank == 2 else (ow,)
    return recipe("pooling", dims, rl, [("X", ("B", "C", *spatial)), ("out", ("B", "C", *output))],
                  "*".join(f"({x})" for x in ("B", "C", *output)), start, ref)


def conv(full, small, *, filter_size=(3, 3), stride=1, pad=0, bias=True, extra=(),
         c_expr="v", torch_expr="v", reduce="", pool_size=1, post="v", torch_post="v", dilation=1):
    dims, rl = values("B C H W N", full), values("B C H W N", small)
    ky, kx = filter_size
    ch = f"((H+{2*pad}-{dilation*(ky-1)+1})//{stride}+1)"
    cw = f"((W+{2*pad}-{dilation*(kx-1)+1})//{stride}+1)"
    oh, ow = f"({ch}//{pool_size})", f"({cw}//{pool_size})"
    args = "X, weight" + (", bias" if bias else "")
    args += "".join(f", {name}" for name, _ in extra)
    sig = ", ".join(f"const float* {name}" for name in args.split(", "))
    helpers = f"""__device__ float point({sig}, int b, int n, int y, int x, int C, int H, int W) {{
    float v=0.f;
    for(int c=0;c<C;++c) {{
        for(int dy=0;dy<{ky};++dy) {{
            int h=y*{stride}-{pad}+dy*{dilation};
            if (h<0 || h>=H) continue;
            for(int dx=0;dx<{kx};++dx) {{
                int w=x*{stride}-{pad}+dx*{dilation};
                if (w>=0 && w<W)
                    v=fmaf(X[((b*C+c)*H+h)*W+w],weight[((n*C+c)*{ky}+dy)*{kx}+dx],v);
            }}
        }}
    }}
    {'v+=bias[n];' if bias else ''}
    return {c_expr};
}}
"""
    call = f"point({args}, b, n, y, x, C, H, W)"
    formulas = f"    int OH={oh.replace('//', '/')}, OW={ow.replace('//', '/')};\n"
    body = formulas + f"""    int x=index%OW, y=index/OW%OH, n=index/OW/OH%N, b=index/OW/OH/N;
    float v = {call};
"""
    torch_conv = (f"v = F.conv2d(X, weight, {'bias' if bias else 'None'}, "
                  f"stride={stride}, padding={pad}, dilation={dilation})\nv = {torch_expr}")
    output = ("B", "N", oh, ow)
    if reduce == "min":
        output = ("B", "1", oh, ow)
        body = formulas + f"""    int x=index%OW, y=index/OW%OH, b=index/OW/OH;
    float v = INFINITY;
    for(int n=0;n<N;++n) v=fminf(v,{call});
"""
        torch_conv += "\nv = v.amin(1,keepdim=True)"
    if reduce in ("maxpool", "avgpool", "poolsum"):
        avg = reduce != "maxpool"
        torch_conv += f"\nv = F.{'avg' if avg else 'max'}_pool2d(v, {pool_size})"
        pool_body = f"""        float v = {'0.f' if avg else '-INFINITY'};
        for(int y=py*{pool_size};y<(py+1)*{pool_size};++y)
            for(int x=px*{pool_size};x<(px+1)*{pool_size};++x)
                {'v +=' if avg else 'v = fmaxf(v,'} {call}{'' if avg else ')'};
        {'v /=' + str(pool_size**2) + '.f;' if avg else ''}
"""
        if reduce == "poolsum":
            output = ("B",)
            body = formulas + f"""    int b=index;
    float sum=0.f;
    for(int n=0;n<N;++n) for(int py=0;py<OH;++py) for(int px=0;px<OW;++px) {{
{pool_body}
        sum+=1.f/(1.f+expf(-v));
    }}
    float v=sum;
"""
            torch_conv += "\nv = v.sigmoid().sum((1,2,3))"
        else:
            body = formulas + f"""    int px=index%OW, py=index/OW%OH, n=index/OW/OH%N, b=index/OW/OH/N;
{pool_body}
"""
    if reduce == "globalavg":
        output = ("B", "N")
        body = formulas + f"""    int n=index%N, b=index/N;
    float v=0.f;
    for(int y=0;y<OH;++y) for(int x=0;x<OW;++x) v += {call};
    v /= OH*OW;
"""
        torch_conv += "\nv = v.mean((-1,-2))"
    buffers = [("X", ("B", "C", "H", "W")), ("weight", ("N", "C", str(ky), str(kx)))]
    if bias:
        buffers.append(("bias", ("N",)))
    return recipe("fused" if c_expr != "v" or reduce else "conv", dims, rl,
                  [*buffers, *extra, ("out", output)], "*".join(output),
                  body + f"    out[index] = {post};", torch_conv + f"\nreturn {torch_post}", helpers=helpers)


def _matmul():
    return {
        1: gemm((4096,4096,4096), (24,64,512)),
        2: gemm((2048,4096,8192), (32,64,512)),
        3: gemm((512,2048,1024,128), (8,32,512,4), mode="bmm"),
        4: gemm((2048,1,1048576), (64,1,1024)),
        6: gemm((256,256,524288), (16,64,2048)),
        7: gemm((32768,32768,64), (24,96,64)),
        8: gemm((8205,5921,2949), (23,61,509)),
        9: gemm((32768,32768,32), (96,16,32)),
        10: gemm((1024,768,2048,16), (8,32,512,4), mode="tensor3"),
        11: gemm((512,768,256,8,256), (3,48,256,2,7), mode="tensor4"),
        13: gemm((4096,4096,4096), (48,48,48), mode="symmetric"),
        14: gemm((4096,4096,4096), (48,48,48), mode="upper"),
        15: gemm((4096,4096,4096), (48,48,48), mode="lower"),
        16: gemm((2048,4096,8192), (24,64,512), mode="ta", full_reduction_block=32),
        17: gemm((2048,4096,8192), (24,64,512), mode="tb"),
        18: gemm((2048,4096,8192), (24,64,512), mode="tab"),
    }


L1 = {
    **_matmul(),
    5: recipe("elementwise", {"M":65536, "D":16384}, {"M":8, "D":512},
              [("X", ("M","D")), ("out", ("M","D"))], "M*D",
              "    out[index] = X[index] * 3.14f;", "return X * 3.14",
              constraints="The upstream scalar argument s is fixed to 3.14."),
    12: recipe("elementwise", {"M":4096, "D":4096}, {"M":8, "D":512},
               [("X", ("M",)), ("Y", ("M","D")), ("out", ("M","D"))], "M*D",
               "    out[index] = X[index/D] * Y[index];", "return X[:,None] * Y"),
    **{i: unary((4096,393216), (4,1024), name) for i, name in {
        19:"relu",20:"leaky",21:"sigmoid",22:"tanh",25:"silu",26:"gelu",27:"selu",
        28:"hardsigmoid",29:"softplus",30:"softsign",31:"elu",32:"hardtanh",
    }.items()},
    23: axis_op((4096,393216), (16,256), "softmax"),
    24: axis_op((4096,393216), (16,256), "logsoftmax"),
    35: axis_op((112,64,512,512,8), (2,16,4,8,8), "group", layout="group"),
    36: axis_op((112,64,512,512), (2,64,4,8), "rms", layout="channel"),
    38: axis_op((32768,65535), (16,256), "l1"),
    39: axis_op((32768,65535), (16,256), "l2"),
    40: axis_op((16,64,256,256), (4,4,4,16), "layer", layout="layer"),
    41: pool((64,192,65536), (2,4,259), size=8, stride=1, pad=4, dilation=3),
    42: pool((32,64,512,512), (2,8,16,17), size=4, stride=1, pad=1),
    44: pool((64,128,65536), (2,4,255), size=8, stride=1, pad=4, average=True),
    45: pool((16,64,2048,2048), (2,8,33,37), size=11, stride=11, average=True),
    **{i: axis_op((128,4096,4095), (2,512,19), name, layout="middle", reduce_output=True)
       for i, name in {47:"sum",48:"mean",49:"max"}.items()},
    50: conv((256,3,224,224,96), (2,3,35,39,12), filter_size=(11,11), stride=4, pad=2),
    55: conv((8,64,512,1024,128), (1,8,17,21,8), bias=False),
    56: conv((8,64,512,256,128), (1,8,17,21,8), bias=False, filter_size=(5,7)),
    62: conv((8,32,512,512,64), (1,8,17,21,8), bias=False, filter_size=(5,9)),
}


def linear(full=(1024,8192,8192), small=(16,96,512), **kw):
    return gemm(full, small, mode="linear", **kw)


def conv2(full, **kw):
    return conv(full, (2, 8, 12, 14, 12), **kw)


L2 = {
    1: conv2((128,64,128,128,128), extra=(("addend",("N",)),),
             c_expr="fmaxf(v,0.f)+addend[n]", torch_expr="v.relu()+addend[None,:,None,None]"),
    4: conv2((64,64,256,256,128), c_expr="mish(mish(v))", torch_expr="F.mish(F.mish(v))"),
    9: linear(c_expr="fmaxf((v-2.f)*1.5f,0.f)", torch_expr="((v-2)*1.5).relu()"),
    12: linear(c_expr="v >= 0.f ? 2.f*v : .2f*v", torch_expr="F.leaky_relu(2*v,.1)"),
    14: gemm((1024,8192,8192), (16,64,512), mode="linear_no_bias", c_expr=".75f*v", torch_expr="v*.75", reduce="sum"),
    25: conv2((128,16,256,256,64), reduce="min", post="tanhf(tanhf(v))", torch_post="v.tanh().tanh()"),
    29: linear(c_expr="mish(mish(v))", torch_expr="F.mish(F.mish(v))"),
    30: linear(small=(16,64,128), group=16, c_expr="clamp(v,-2.f,2.f)", torch_expr="v.clamp(-2,2)"),
    31: conv2((128,64,128,128,128), extra=(("addend",("N",)),), c_expr="2.f*(fminf(v,.5f)+addend[n])",
              torch_expr="2*(v.clamp(max=.5)+addend[None,:,None,None])"),
    32: conv2((64,64,256,256,128), c_expr="2.f*v", torch_expr="2*v", reduce="min"),
    33: linear(small=(8,64,128), extra=(("scale",("N",)),), batchnorm=True,
               before="v*scale[col]", torch_before="z*scale"),
    35: conv2((128,64,128,128,128), c_expr="(v-.5f)*clamp((v+2.5f)/6.f,0.f,1.f)",
              torch_expr="F.hardswish(v-.5)", reduce="maxpool", pool_size=2,
              post="mish(v)", torch_post="F.mish(v)"),
    37: linear((32768,4096,1024), (8,128,128), group=64, extra=(("addend",("N",)),),
               before="v/(1.f+expf(-v))+addend[col]", torch_before="F.silu(z)+addend"),
    39: linear((16384,4096,4096), (12,64,128), extra=(("scale",("N",)),), batchnorm=True,
               before="v*scale[col]", torch_before="z*scale"),
    40: linear((16384,4096,4096), c_expr="1.5f*v", torch_expr="v*.5+v"),
    41: linear((16384,4096,4096), (12,64,128), batchnorm=True,
               c_expr="fmaxf(gelu(v),0.f)", torch_expr="F.gelu(v).relu()"),
    46: conv2((128,64,128,128,128), c_expr="tanhf(v-.5f)-.2f",
              torch_expr="(v-.5).tanh()-.2", reduce="avgpool", pool_size=2),
    51: linear((2048,8192,8192), (8,128,128), extra=(("subtract",("N",)),), reduce="residualmean",
               c_expr="v-subtract[col]", torch_expr="v-subtract"),
    53: linear((2048,8192,8192), c_expr="gelu(clamp(.5f*v,-2.f,2.f))", torch_expr="F.gelu((v*.5).clamp(-2,2))"),
    54: conv2((64,64,256,256,64), extra=(("scale",("N",)),),
              c_expr="gelu(v*scale[n] >= 0.f ? v*scale[n] : .01f*v*scale[n])",
              torch_expr="F.gelu(F.leaky_relu(v*scale[None,:,None,None]))"),
    55: linear((128,32768,32768), (16,96,512), reduce="poolsum", pool=2),
    56: linear((128,32768,32768), (16,96,512), reduce="sum", c_expr="1.f/(1.f+expf(-v))", torch_expr="v.sigmoid()"),
    57: conv2((128,8,128,128,64), c_expr="fmaxf(v,0.f)*clamp((fmaxf(v,0.f)+3.f)/6.f,0.f,1.f)",
              torch_expr="F.hardswish(v.relu())"),
    59: linear((128,32768,32768), c_expr="2.f*v/(1.f+expf(-v))", torch_expr="2*F.silu(v)"),
    62: linear(small=(4,1024,64), group=512, c_expr="v >= 0.f ? 2.f*v : .02f*v", torch_expr="2*F.leaky_relu(v)"),
    63: linear(c_expr=".5f*fmaxf(v,0.f)", torch_expr="v.relu()/2"),
    64: linear(small=(16,96,256), reduce="logsumexp"),
    65: conv2((128,8,384,384,64), reduce="poolsum", pool_size=4),
    67: conv2((128,8,256,256,64), c_expr="gelu(v)", torch_expr="F.gelu(v)", reduce="globalavg"),
    68: linear((128,16384,16384), extra=(("limit",("1",)),),
               c_expr="fminf(v,limit[0])-limit[0]", torch_expr="torch.minimum(v,limit)-limit"),
    69: conv2((128,8,128,128,64), c_expr="fmaxf(v*clamp((v+3.f)/6.f,0.f,1.f),0.f)",
              torch_expr="F.hardswish(v).relu()"),
    70: linear(c_expr="v+2.f/(1.f+expf(-v))", torch_expr="v+2*v.sigmoid()"),
    71: conv2((128,8,128,128,64), c_expr="v>=0.f ? .5f*v : .005f*v", torch_expr="F.leaky_relu(v/2)"),
    76: gemm((1024,8192,8192), (16,96,512), mode="linear_no_bias", extra=(("bias",("N",)),),
             c_expr="fmaxf(v+bias[col],0.f)", torch_expr="(v+bias).relu()"),
    80: linear(reduce="zero"),
    81: linear(c_expr="tanhf(clamp(v/(2.f*(1.f+expf(-v))),-1.f,1.f))",
               torch_expr="(F.silu(v)/2).clamp(-1,1).tanh().clamp(-1,1)"),
    82: conv2((128,8,256,256,64), extra=(("addend",("N",)),),
              c_expr="2.f*tanhf(v)+addend[n]", torch_expr="2*v.tanh()+addend[None,:,None,None]",
              reduce="maxpool", pool_size=4),
    86: linear(c_expr="gelu(.1f*v)", torch_expr="F.gelu(v/10)"),
    87: conv2((128,8,256,256,64), c_expr="mish(v-.5f-.2f)", torch_expr="F.mish(v-.5-.2)"),
    88: linear(small=(4,512,128), group=256, extra=(("scale",("N",)),),
               c_expr="v*scale[col]/(1.f+expf(-v))/(1.f+expf(-v*scale[col]/(1.f+expf(-v))))",
               torch_expr="F.silu(F.silu(v)*scale)"),
    94: linear(small=(4,512,128), group=256, extra=(("addend",("N",)),),
               before="mish(clamp(v+addend[col],-1.f,1.f))",
               torch_before="F.mish((z+addend).clamp(-1,1))"),
    95: linear(extra=(("addend",("N",)),),
               c_expr="clamp(gelu(tanhf((v+addend[col])/(1.f+expf(-v-addend[col])))),-1.f,1.f)",
               torch_expr="F.gelu(F.silu(v+addend).tanh()).clamp(-1,1)"),
    98: linear(small=(16,96,256), reduce="poolmax", pool=16),
    99: linear(small=(8,64,128), reduce="softmax", c_expr="gelu(v)", torch_expr="F.gelu(v)"),
}
SPECS = {1: L1, 2: L2}


def frontier_tasks():
    rms = recipe(
        "norm", {"M":16,"D":5120}, {"M":16,"D":5120},
        [("X",("M","D")),("R",("M","D")),("weight",("D",)),("out",("M","D"))],
        "M*D", """    int row=index/D, j=index%D;
    float sq=0.f;
    for(int k=0;k<D;++k) { float x=X[row*D+k]+R[row*D+k]; sq=fmaf(x,x,sq); }
    out[index]=(X[index]+R[index])*rsqrtf(sq/D+1.e-6f)*weight[j];""",
        "v = X+R\nreturn v*torch.rsqrt(v.square().mean(-1,keepdim=True)+1e-6)*weight",
    )
    swiglu = recipe(
        "fused", {"M":16,"D":17408}, {"M":16,"D":17408},
        [("gate",("M","D")),("up",("M","D")),("out",("M","D"))],
        "M*D", """    float v=gate[index]; out[index]=v*up[index]/(1.f+expf(-v));""",
        "return F.silu(gate)*up",
    )

    def rope(h, d):
        dims = {"M":16,"H":h,"D":d}
        return recipe(
            "elementwise", dims, dims,
            [("X",("M","H","D")),("cs",("M","D//2")),("sn",("M","D//2")),
             ("out",("M","H","D"))],
            "M*H*D", """    int j=index%D, row=index/D, m=row/H, half=D/2;
    float rotated=j<half ? -X[index+half] : X[index-half];
    out[index]=X[index]*cs[m*half+j%half]+rotated*sn[m*half+j%half];""",
            """lo, hi = X.chunk(2, dim=-1)
return torch.cat((lo*cs[:,None,:]-hi*sn[:,None,:], hi*cs[:,None,:]+lo*sn[:,None,:]), -1)""",
            boundary={**dims, "M":19}, constraints="D is even. Sine and cosine tables are provided.",
        )

    gqa_dims = {"H":64,"G":8,"S":512,"D":128}
    gqa = recipe(
        "attention", gqa_dims, gqa_dims,
        [("Q",("H","D")),("Keys",("G","S","D")),("V",("G","S","D")),("out",("H","D"))],
        "H*D", """    int h=index/D, col=index%D, g=h/(H/G);
    float scale=rsqrtf(float(D)), hi=-INFINITY, denom=0.f, result=0.f;
    for(int s=0;s<S;++s) {
        float score=0.f;
        for(int j=0;j<D;++j) score=fmaf(Q[h*D+j],Keys[(g*S+s)*D+j],score);
        score*=scale;
        float next=fmaxf(hi,score), a=expf(hi-next), b=expf(score-next);
        denom=denom*a+b;
        result=fmaf(result,a,b*V[(g*S+s)*D+col]);
        hi=next;
    }
    out[index]=result/denom;""",
        """return F.scaled_dot_product_attention(
    Q[None,:,None,:], Keys[None,:,:,:], V[None,:,:,:], enable_gqa=True)[0,:,0,:]""",
        boundary={**gqa_dims, "S":515},
        constraints="H is a multiple of G. One query per head attends to the entire pre-filled KV sequence.",
    )
    router_dims = {"M":16,"D":7168,"E":256,"T":8}
    router = recipe(
        "router", router_dims, router_dims,
        [("X",("M","D")),("weight",("E","D")),("out",("M","T"))], "M",
        """    float best[16];
    for(int i=0;i<T;++i) best[i]=-INFINITY;
    for(int e=0;e<E;++e) {
        float score=0.f;
        for(int j=0;j<D;++j) score=fmaf(X[index*D+j],weight[e*D+j],score);
        for(int i=0;i<T;++i) {
            float next=fmaxf(best[i],score);
            score=fminf(best[i],score);
            best[i]=next;
        }
    }
    for(int i=0;i<T;++i) out[index*T+i]=best[i];""",
        "return F.linear(X,weight).topk(T,dim=-1).values",
        boundary={**router_dims,"M":19},
        constraints="1 <= T <= 16 and T <= E. Return descending raw top-k logits, before gating and expert dispatch.",
    )
    rows = (
        ("qwen35-residual-rmsnorm","Qwen3.5-27B residual + RMSNorm",rms),
        ("qwen35-swiglu","Qwen3.5-27B SwiGLU activation",swiglu),
        ("llama3-rope","Llama 3 8B RoPE",rope(40,128)),
        ("qwen35-rope","Qwen3.5-27B RoPE rotation over the supplied rotary channels",rope(28,256)),
        ("muse-qkv","Muse Spark Open TP8 decode QKV/gate projection",gemm((16,2304,8192),(16,2304,8192),mode="tb")),
        ("llama3-o","Llama 3 8B decode output projection",gemm((16,4096,4096),(16,4096,4096),mode="tb")),
        ("llama70-gqa","Llama 3 70B grouped-query decode attention",gqa),
        ("deepseek-router","DeepSeek-V3 top-8 router logits",router),
    )
    return [
        emit({"id": f"{identifier}/tier_c", "name": name, "provenance": "benchmarks/llm_layer_suite/model_matrix.json",
              "precision": "fp32 CUDA-Raw adaptation with synthetic activations and weights"},
             spec, "tier_c")
        for identifier, name, spec in rows
    ]
