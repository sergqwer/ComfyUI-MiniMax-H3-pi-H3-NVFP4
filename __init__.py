"""MiniMax H3 / pi-H3 NVFP4 runtime speedups for ComfyUI (Windows, RTX 50 / sm_120).

Nodes
- H3 Fused Modulation (Spark): the DiT block's RMSNorm + modulation and the gated residuals run as fused Triton
  kernels, Spark-H3's attention is kept. Modulation and gates are bit-exact; the fused RMSNorm differs from the
  two-kernel path in about 3.5e-6 of the elements by one bf16 ulp (another fp32 summation order).
- H3 Engine Options: DWD head pixels finished on the GPU (bit-identical), Spark top-k ratio per sampling step,
  NVFP4 input scales from the fused norm's row maxima (bit-identical).

Also, on import: an exact, faster NVFP4 input amax, and a larger stack for ComfyUI's prompt worker thread
(comfy_aimdo overflowed the default one when it freed the allocation graph of a 30 s clip).
"""
import logging
import os
import threading

import torch
import comfy.ldm.minimax.model as M

# The prompt worker thread starts after custom nodes are imported (main.py), so it gets this stack size.
try:
    threading.stack_size(int(os.environ.get("H3_WORKER_STACK_MIB", "128")) << 20)
except (ValueError, RuntimeError) as e:
    logging.warning("H3-NVFP4: worker stack size not changed (%s)", e)


# ---- NVFP4 input amax from the row maxima that the fused norm kernel writes (qkv and fc1 inputs): no extra pass
ROWMAX = {"h": None, "rowmax": None, "version": None, "hits": 0, "misses": 0}
ROWMAX_ON = [os.environ.get("H3_ROWMAX_AMAX", "1") != "0"]


def _registered_amax(tensor):
    """max |tensor| from the row maxima of the registered norm output when tensor is a row slice of it (same
    storage, unmodified since), else None. Exact: the same max over the same bf16 values."""
    h = ROWMAX["h"]
    if h is None or tensor.dim() != 2 or tensor.dtype != h.dtype or tensor.shape[1] != h.shape[1]:
        return None
    if tensor.stride() != h.stride() or (ROWMAX["version"] is not None and h._version != ROWMAX["version"]):
        return None
    off = tensor.data_ptr() - h.data_ptr()
    row = h.stride(0) * h.element_size()
    if off < 0 or off % row:
        return None
    r0 = off // row
    r1 = r0 + tensor.shape[0]
    if r1 > h.shape[0] or tensor.untyped_storage().data_ptr() != h.untyped_storage().data_ptr():
        return None
    return ROWMAX["rowmax"][r0:r1].amax().to(h.dtype)


def _install_fast_amax():
    """torch.amax(x.abs()) writes a full |x| copy first; vector_norm(inf) reads x once and returns the same max in
    the same dtype (bit-identical scale). Patches the layout class ComfyUI registers (comfy.quant_ops subclasses
    the comfy_kitchen layout and overrides quantize). Off with H3_FAST_AMAX=0."""
    if os.environ.get("H3_FAST_AMAX", "1") == "0":
        return
    try:
        from comfy_kitchen.tensor import nvfp4 as _nv
        from comfy_kitchen.tensor.base import get_layout_class
        cls_nv = get_layout_class("TensorCoreNVFP4Layout")
    except Exception as e:
        logging.warning("H3-NVFP4: fast amax not installed (%s)", e)
        return
    inf = float("inf")
    q_nv = cls_nv.quantize.__func__

    def quantize_nv(cls, tensor, scale=None, **kw):
        if ROWMAX_ON[0] and (scale is None or (isinstance(scale, str) and scale == "recalculate")) and tensor.dim() == 2:
            amax = _registered_amax(tensor)
            if amax is None:
                amax = torch.linalg.vector_norm(tensor, ord=inf)
                ROWMAX["misses"] += 1
            else:
                ROWMAX["hits"] += 1
            scale = amax / (_nv.F8_E4M3_MAX * _nv.F4_E2M1_MAX)
        return q_nv(cls, tensor, scale, **kw)

    cls_nv.quantize = classmethod(quantize_nv)
    logging.info("H3-NVFP4: fast amax for NVFP4 input scales on %s.%s", cls_nv.__module__, cls_nv.__name__)


_install_fast_amax()


# ---- fused DiT block forward
_FUSION = {"key": None, "idx": None}


def _fz():
    from . import h3_fusion      # sol-attn's bit-exact modulation / gate kernels (Apache-2.0, see NOTICE)
    return h3_fusion


def _rms_mod(x, norm, shift, scale, idx):
    """rms_norm(x, norm.weight, norm.eps) + modulation in one Triton pass (rmsmod.py)."""
    from .rmsmod import rms_mod
    import comfy.model_management as mm
    eps = norm.eps if norm.eps is not None else torch.finfo(x.dtype).eps
    rowmax = torch.empty(x.shape[0], dtype=torch.float32, device=x.device) if ROWMAX_ON[0] else None
    if norm.weight is None:
        h = rms_mod(x, torch.ones(x.shape[-1], dtype=x.dtype, device=x.device), eps, shift, scale, idx, rowmax=rowmax)
    elif hasattr(norm, "cast_weight") and (getattr(norm, "comfy_cast_weights", False) or len(getattr(norm, "weight_function", ())) > 0):
        # the module's own weight path (dynamic VRAM, weight patches)
        with norm.cast_weight(x) as (w, _b):
            h = rms_mod(x, mm.cast_to(w, dtype=x.dtype, device=x.device), eps, shift, scale, idx, rowmax=rowmax)
    else:
        h = rms_mod(x, mm.cast_to(norm.weight, dtype=x.dtype, device=x.device), eps, shift, scale, idx, rowmax=rowmax)
    if rowmax is not None:
        # inference tensors carry no version counter; the registration is dropped right after the block's consumer
        ROWMAX.update(h=h, rowmax=rowmax, version=None if h.is_inference() else h._version)
    return h


def _fused_forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options, attention):
    """DiTBlock.forward with fused modulation / gated-residual kernels, keeping the attention callable that Spark
    passes in."""
    fz = _fz()
    attention = self.attn if attention is None else attention
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
    key = (str(x.device), int(x.shape[0]), tuple((int(a), int(b), int(r)) for a, b, r in mod_segments))
    if key != _FUSION["key"]:
        _FUSION["idx"] = fz.make_segment_index(x.shape[0], key[2], x.device)
        _FUSION["key"] = key
    idx = _FUSION["idx"]
    fused_norm = getattr(self, "_h3fused_norm", False) and x.is_contiguous()
    h = _rms_mod(x, self.norm1, shift_msa, scale_msa, idx) if fused_norm else \
        fz.fused_modulate_(self.norm1(x), shift_msa, scale_msa, idx)
    a = attention(h, rope_freqs=rope_freqs, transformer_options=transformer_options)
    ROWMAX.update(h=None, rowmax=None, version=None)
    x = fz.fused_gate_add_(x, gate_msa, a, idx)
    fused_norm = getattr(self, "_h3fused_norm", False) and x.is_contiguous()
    h = _rms_mod(x, self.norm2, shift_mlp, scale_mlp, idx) if fused_norm else \
        fz.fused_modulate_(self.norm2(x), shift_mlp, scale_mlp, idx)
    y = self.mlp(h)
    ROWMAX.update(h=None, rowmax=None, version=None)
    return fz.fused_gate_add_(x, gate_mlp, y, idx)


_orig_forward = M.DiTBlock.forward


def _forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
    if getattr(self, "_h3fused", False) and x.dtype == torch.bfloat16 and x.is_cuda and x.ndim == 2:
        return _fused_forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options, attention)
    return _orig_forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options=transformer_options,
                         attention=attention)


M.DiTBlock.forward = _forward


# ---- engine options (set per prompt by H3EngineOptions)
ENGINE = {"dwd_gpu_pixels": False, "patched": False, "topk_schedule": []}


def _find_module(suffix, attr):
    import sys
    for n, m in list(sys.modules.items()):
        if n.endswith(suffix) and hasattr(m, attr):
            return m
    return None


def _refine_gpu_pixels(self, x, geo, latent_shape):
    """SolH3DWDHead.refine (ComfyUI-piFlow) with the pixel tail on the GPU: per native block, de-normalize + clamp +
    to [0, 1] in fp32 on the GPU (the same ops in the same order as the CPU path), permute to IMAGE layout and copy
    fp16 to the intermediate device. Returns the finished (F, H, W, 3) fp16 IMAGE, bit-identical to the original."""
    S = _find_module("architectures.sol_h3", "SolH3DWDHead")
    import comfy.ops
    import comfy.model_management as mm
    T, H, W = latent_shape
    heads, dh, D, Sg, R = self.heads, self.dim_head, self.dim, self.num_global, self.ring
    dev = x.device
    rows, slot_rows = geo["rows"], geo["slot_rows"]
    gslot = geo["gslot"].to(dev)
    shifts = [(sh["ids"].to(dev), [[(qi.to(dev), ki.to(dev)) for qi, ki in wins] for wins in sh["windows_at"]],
               sh["blocks_at"]) for sh in geo["shifts"]]
    q, k, v = (torch.empty(R * slot_rows, heads, dh, dtype=x.dtype, device=dev) for _ in range(3))
    attn_out = torch.empty(R * slot_rows, D, dtype=x.dtype, device=dev)
    for li, blk in enumerate(self.blocks):
        attn, (ids, windows_at, blocks_at) = blk.attn, shifts[li % 2]
        for b, (r0, r1) in enumerate(rows):
            s0 = (b % R) * slot_rows
            s1 = s0 + r1 - r0
            qkv = comfy.ops.linear_input_act(attn.to_qkv, x[r0:r1], "rms_norm", act_weight=blk.norm1)
            qq, kk, vv = qkv.view(1, r1 - r0, heads, 3 * dh).chunk(3, -1)
            qq, kk = attn.rms_rope(qq, kk, self.pos_embed(ids[None, r0:r1].to(x.dtype)))
            q[s0:s1], k[s0:s1], v[s0:s1] = qq[0], kk[0], vv[0]
            for qi, ki in windows_at[b]:
                attn_out[qi] = attn.attention(*(t.transpose(1, 2) for t in (q[qi], k[ki], v[ki])))
            gs = gslot[b]
            attn_out[gs] = S.optimized_attention(*(t[None].transpose(1, 2) for t in (q[gs], k[s0:s1], v[s0:s1])),
                                                 heads, skip_reshape=True)[0]
            for c in blocks_at[b]:
                c0, c1 = rows[c]
                cs = (c % R) * slot_rows
                x[c0:c1] = blk.post_attention(attn_out[cs:cs + c1 - c0], x[c0:c1])
    del q, k, v, attn_out, shifts
    PATCH, PATCH_T, OUT_CH = S.PATCH, S.PATCH_T, S.OUT_CH
    first_t = PATCH_T - S.FRAMES_TO_TRIM
    num_frames = sum(first_t + ((r1 - r0 - Sg) // (H * W) - 1) * PATCH_T for r0, r1 in rows)
    pixels = torch.empty(num_frames, H * PATCH, W * PATCH, OUT_CH, dtype=torch.float16, device=mm.intermediate_device())
    mean = torch.tensor(S.COLOR_MEAN, device=dev).view(-1, 1, 1)
    std = torch.tensor(S.COLOR_STD, device=dev).view(-1, 1, 1)
    f0 = 0
    for r0, r1 in rows:
        n = (r1 - r0 - Sg) // (H * W)
        y = self.norm_out(x[r0:r1 - Sg]).view(n, H, W, D)
        out = [self.first_frame_proj_out(y[:1]).view(H, W, OUT_CH, first_t, PATCH, PATCH).permute(
            3, 2, 0, 4, 1, 5).reshape(first_t, OUT_CH, H * PATCH, W * PATCH)]
        if n > 1:
            out.append(self.proj_out(y[1:]).view(n - 1, H, W, OUT_CH, PATCH_T, PATCH, PATCH).permute(
                0, 4, 3, 1, 5, 2, 6).reshape((n - 1) * PATCH_T, OUT_CH, H * PATCH, W * PATCH))
        out = torch.cat(out).float()
        out.mul_(std).add_(mean).clamp_(-1, 1).add_(1).mul_(0.5)
        pixels[f0:f0 + out.shape[0]].copy_(out.permute(0, 2, 3, 1).half())
        f0 += out.shape[0]
    return pixels


def _decode_gpu_pixels(orig_decode):
    def decode(self, h, t_emb, mod_segments, layout):
        if not ENGINE["dwd_gpu_pixels"]:
            return orig_decode(self, h, t_emb, mod_segments, layout)
        _, latent_t, latent_h, latent_w, _ = layout.signature
        va, vb, _ = next(s for s in layout.segments if s[2] == "video")
        row = next(r for a, b, r in mod_segments if (a, b) == (va, vb)) // 3
        head = self.dwd_pixel_refiner
        expanded = head.expand(self.dwd_norm_out(h[va:vb], t_emb, row)[None], (latent_t, latent_h // 2, latent_w // 2))
        return _refine_gpu_pixels(head, *expanded)
    return decode


def _install_engine_patches():
    if ENGINE["patched"]:
        return
    D = _find_module("architectures.minimax_h3_dwd", "MiniMaxH3DWD")
    if D is not None and _find_module("architectures.sol_h3", "SolH3DWDHead") is not None:
        D.MiniMaxH3DWD.decode = _decode_gpu_pixels(D.MiniMaxH3DWD.decode)
    else:
        logging.warning("H3-NVFP4: ComfyUI-piFlow DWD modules not found, dwd_gpu_pixels has no effect")
    B = _find_module("comfyui_backend", "_topk_ratio")
    if B is not None:
        orig_topk = B._topk_ratio

        def topk_ratio(controller, layout):
            sch = ENGINE["topk_schedule"]
            i = int(getattr(controller, "evaluation_index", -1))
            if sch and controller.config.topk_mode == "topk_ratio" and 0 <= i:
                return sch[min(i, len(sch) - 1)]
            return orig_topk(controller, layout)
        B._topk_ratio = topk_ratio
    else:
        logging.warning("H3-NVFP4: Spark-H3 backend not found, topk_schedule has no effect")
    ENGINE["patched"] = True
    logging.info("H3-NVFP4: engine patches installed (dwd decode %s, spark top-k %s)", D is not None, B is not None)


class H3EngineOptions:
    """Engine switches for the MiniMax H3 / pi-H3 workflow (they stay in effect until changed)."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "dwd_gpu_pixels": ("BOOLEAN", {"default": True, "tooltip":
                "Finish the DWD head's pixels on the GPU (bit-identical frames, ~0.7 s faster per 10 s clip)."}),
            "topk_schedule": ("STRING", {"default": "0.05,0.05,0.10,0.10", "tooltip":
                "Spark top-k ratio per sampling step (comma-separated, the last value repeats). Overrides the "
                "Spark node's topk_ratio. Empty = use the Spark node's value."}),
            "rowmax_amax": ("BOOLEAN", {"default": True, "tooltip":
                "Take the NVFP4 input scale of qkv/fc1 from the fused norm's row maxima (bit-identical)."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "MiniMax H3 NVFP4"

    def apply(self, model, dwd_gpu_pixels=True, topk_schedule="0.05,0.05,0.10,0.10", rowmax_amax=True):
        _install_engine_patches()
        logging.info("H3-NVFP4: NVFP4 amax since the last prompt: %d from row maxima, %d by a full pass",
                     ROWMAX["hits"], ROWMAX["misses"])
        ROWMAX.update(hits=0, misses=0)
        ROWMAX_ON[0] = bool(rowmax_amax)
        ENGINE["topk_schedule"] = [float(v) for v in topk_schedule.replace(" ", "").split(",") if v]
        ENGINE["dwd_gpu_pixels"] = bool(dwd_gpu_pixels)
        logging.info("H3-NVFP4: dwd_gpu_pixels %s, topk_schedule %s, rowmax_amax %s", dwd_gpu_pixels,
                     ENGINE["topk_schedule"] or "Spark node setting", rowmax_amax)
        return (model,)


class H3FusedModulationSpark:
    """Fused RMSNorm + modulation and gated residuals for the H3 DiT, keeping Spark-H3's attention."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "enabled": ("BOOLEAN", {"default": True})},
                "optional": {"fused_norm": ("BOOLEAN", {"default": True, "tooltip":
                    "Fuse RMSNorm into the modulation kernel too (~3.5e-6 of the elements differ by 1 bf16 ulp)."})}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "MiniMax H3 NVFP4"

    def apply(self, model, enabled, fused_norm=True):
        for blk in model.model.diffusion_model.blocks:
            blk._h3fused = bool(enabled)
            blk._h3fused_norm = bool(enabled and fused_norm)
        if enabled:
            _fz()
        return (model,)


NODE_CLASS_MAPPINGS = {"H3EngineOptions": H3EngineOptions, "H3FusedModulationSpark": H3FusedModulationSpark}
NODE_DISPLAY_NAME_MAPPINGS = {"H3EngineOptions": "H3 Engine Options", "H3FusedModulationSpark": "H3 Fused Modulation (Spark)"}
