"""Fused RMSNorm + H3 modulation: h = modulate(rms_norm(x, w, eps), shift[row], scale[row]) in one pass over x.
Reference = torch.nn.functional.rms_norm (bf16 out) followed by sol-attn's bit-exact fused_modulate_ (eager H3 math:
x.mul_(1 + scale.bf16).add_(shift.bf16), each op rounded to bf16). The norm's output is rounded to bf16 before the
modulation, like the two-kernel path; VARIANT picks the fp32 order of x * rstd * w that best matches PyTorch.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _rbf16(v):
    bits = v.to(tl.int32, bitcast=True)
    bits = bits + 0x7FFF + ((bits >> 16) & 1)
    return (bits & -65536).to(tl.float32, bitcast=True)


@triton.jit
def _rms_mod_kernel(x_ptr, w_ptr, scale_ptr, shift_ptr, row_index_ptr, out_ptr, rowmax_ptr, width, eps,
                    sx, ss, sh, so, BLOCK: tl.constexpr, VARIANT: tl.constexpr, ROWMAX: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    valid = cols < width
    x = tl.load(x_ptr + row * sx + cols, mask=valid, other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / width
    rstd = tl.math.rsqrt(ms + eps)
    w = tl.load(w_ptr + cols, mask=valid, other=0.0).to(tl.float32)
    if VARIANT == 0:
        y = _rbf16((x * rstd) * w)
    elif VARIANT == 1:
        y = _rbf16(w * (x * rstd))
    else:
        y = _rbf16(_rbf16(x * rstd) * w)
    t = tl.load(row_index_ptr + row)
    scale = _rbf16(tl.load(scale_ptr + t * ss + cols, mask=valid, other=0.0).to(tl.float32))
    shift = _rbf16(tl.load(shift_ptr + t * sh + cols, mask=valid, other=0.0).to(tl.float32))
    one_plus = _rbf16(1.0 + scale)
    h = _rbf16(_rbf16(y * one_plus) + shift)
    tl.store(out_ptr + row * so + cols, h.to(tl.bfloat16), mask=valid)
    if ROWMAX:      # max |h| of the row (h is already bf16-exact), for the next layer's NVFP4 input scale
        tl.store(rowmax_ptr + row, tl.max(tl.where(valid, tl.abs(h), 0.0), axis=0))


def rms_mod(x, w, eps, shift, scale, row_index, out=None, variant=0, rowmax=None):
    """x [T, D] bf16 contiguous rows; w [D]; shift/scale [rows, D] (bf16/fp32); row_index [T] int32.
    rowmax: optional fp32 [T] that receives max |out| per row."""
    T, D = x.shape
    out = torch.empty_like(x) if out is None else out
    BLOCK = triton.next_power_of_2(D)
    _rms_mod_kernel[(T,)](x, w, scale, shift, row_index, out, out if rowmax is None else rowmax, D, float(eps),
                          x.stride(0), scale.stride(0), shift.stride(0), out.stride(0),
                          BLOCK=BLOCK, VARIANT=variant, ROWMAX=rowmax is not None, num_warps=8)
    return out


if __name__ == "__main__":
    import importlib.util, sys, time
    spec = importlib.util.spec_from_file_location(
        "h3f", r"D:\Projects\ComfyUI\custom_nodes\ComfyUI-sol-attn\sol_kernel\h3_fusion.py")
    fz = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fz)
    torch.manual_seed(0)
    T, D, eps = 73600, 5376, 1e-6
    x = (torch.randn(T, D, device="cuda") * torch.rand(1, D, device="cuda") * 4).bfloat16()
    x[:, 17] *= 40                                                      # an outlier channel
    w = (torch.rand(D, device="cuda") + 0.5).bfloat16()
    scale = (torch.randn(3, D, device="cuda") * 0.3).float()
    shift = (torch.randn(3, D, device="cuda") * 0.3).float()
    segs = [(0, 1024, 0), (1024, 72000, 1), (72000, T, 2)]
    idx = fz.make_segment_index(T, segs, x.device)

    def ref():
        h = torch.nn.functional.rms_norm(x, (D,), weight=w, eps=eps)
        return fz.fused_modulate_(h, shift, scale, idx)

    r = ref()
    for v in (0, 1, 2):
        o = rms_mod(x, w, eps, shift, scale, idx, variant=v)
        ne = (o != r)
        print("variant %d: mismatching elements %d of %d (%.2e), max abs diff %.3e" % (
            v, int(ne.sum()), ne.numel(), float(ne.float().mean()), float((o.float() - r.float()).abs().max())))

    def t(fn, n=20):
        fn(); torch.cuda.synchronize(); a = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize(); return (time.perf_counter() - a) / n * 1e3
    print("rms_norm + fused_modulate_: %.3f ms | fused rms_mod: %.3f ms" % (t(ref), t(lambda: rms_mod(x, w, eps, shift, scale, idx))))
