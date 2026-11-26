"""Post-install check: CUDA build of PyTorch on an sm_120 GPU, a Triton kernel (TinyCC launcher + ptxas), an NVFP4
GEMM through comfy_kitchen, the Spark-H3 CUDA backend and the H.264 NVENC encoder in PyAV.
Exit code: 0 all good, 2 all good except NVENC (videos fall back to libx264), 1 something required failed.

    python smoke_test.py <ComfyUI dir>
"""
import sys
import traceback

ok = True


def check(name, fn, required=True):
    global ok
    try:
        info = fn()
        print("  [ok]   %-26s %s" % (name, info or ""))
        return True
    except Exception as e:
        print("  [%s] %-26s %s" % ("FAIL" if required else "warn", name, e))
        if required:
            traceback.print_exc()
            ok = False
        return False


def t_torch():
    import torch
    assert torch.cuda.is_available(), "torch.cuda.is_available() is False (CPU build of torch?)"
    cap = torch.cuda.get_device_capability()
    assert cap >= (12, 0), "compute capability %s, sm_120 needed" % (cap,)
    return "torch %s, CUDA %s, %s, sm_%d%d" % (torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), *cap)


def t_triton():
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def add(x, y, out, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        tl.store(out + i, tl.load(x + i, m) + tl.load(y + i, m), m)

    x = torch.arange(1000, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)
    add[(4,)](x, x, out, 1000, BLOCK=256)
    assert torch.equal(out, 2 * x), "wrong result"
    return "triton %s, test kernel compiled and ran" % triton.__version__


def t_nvfp4():
    import torch
    import comfy_kitchen as ck
    torch.manual_seed(0)
    a = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(384, 512, device="cuda", dtype=torch.bfloat16)
    sa = (a.abs().amax().float() / (448.0 * 6.0)).reshape(())
    sb = (b.abs().amax().float() / (448.0 * 6.0)).reshape(())
    qa, ba = ck.quantize_nvfp4(a, sa)
    qb, bb = ck.quantize_nvfp4(b, sb)
    y = ck.scaled_mm_nvfp4(qa, qb, sa, sb, ba, bb, out_dtype=torch.bfloat16)
    ref = a.float() @ b.float().t()
    rel = float((y.float() - ref).norm() / ref.norm())
    assert rel < 0.25, "NVFP4 GEMM error %.3f" % rel
    import importlib.metadata as md
    return "comfy-kitchen %s, NVFP4 GEMM rel. error %.3f" % (md.version("comfy-kitchen"), rel)


def t_spark():
    from spark_h3_kitchen.backends import cuda as sk
    assert hasattr(sk, "spark_attn"), "spark_attn missing"
    import importlib.metadata as md
    return "spark-h3-kitchen %s" % md.version("spark-h3-kitchen")


def t_nvenc():
    import av
    import numpy as np
    import io
    buf = io.BytesIO()
    with av.open(buf, "w", format="mp4") as f:
        s = f.add_stream("h264_nvenc", rate=24)
        s.width, s.height, s.pix_fmt = 256, 256, "yuv420p"
        for i in range(8):
            frame = av.VideoFrame.from_ndarray(np.full((256, 256, 3), i * 20, np.uint8), format="rgb24")
            for p in s.encode(frame.reformat(format="yuv420p")):
                f.mux(p)
        for p in s.encode():
            f.mux(p)
    assert buf.tell() > 0
    return "PyAV %s, h264_nvenc encodes" % av.__version__


print("Installation check")
check("PyTorch + GPU", t_torch)
check("Triton", t_triton)
check("NVFP4 (comfy_kitchen)", t_nvfp4)
check("Spark-H3 kernels", t_spark)
nvenc = check("NVENC (video save)", t_nvenc, required=False)
sys.exit(1 if not ok else (0 if nvenc else 2))
