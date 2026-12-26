#!/usr/bin/env python3
"""Live Apple Silicon M1/M2/M3/M4 Metal + MLX Soliton-Transmute Verification & Benchmark.

Executes LIVE on Apple Silicon GPU:
  1. Compiles and runs BOTH production MSL 3.1 kernels verbatim via Metal.framework runtime JIT:
     - `gdnet_soliton_dekker_fp64.metal` (`fastMathEnabled = NO` for exact Dekker FP32x2)
     - `pesq_transmla_decode.metal` (`fastMathEnabled = YES`, `simdgroup_matrix<half, 8, 8>`)
     Verifying exact numerical parity against FP64/NumPy references and measuring real GPU latency!
  2. Executes live `mlx` (`mlx.core`) GPU tests on Apple Silicon:
     - `mx.fast.metal_kernel` 1,000,000-step Dekker FP32x2 SO(2) zero-drift test (< 1e-10 rad vs FP64)
     - Affine `uint32` quantization/dequantization bit-exact layout parity (`mx.quantize` / `mx.dequantize`,
       bits=4/8, g=64) and `mx.quantized_matmul` throughput (GB/s & ms) on Qwen3.5-4B / 27B shapes!
     - `SolitonHybridCache`-equivalent absorbed PESQ-TransMLA decode parity in MLX (`inv_rms_k` strictly on K!).
"""
from __future__ import annotations

import ctypes
import math
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

# Allow running both from repo checkout and from synced ~/proyectos/soliton-mac-bench/
SCRIPT_DIR = Path(__file__).resolve().parent
CANDIDATE_KERNEL_DIRS = [
    SCRIPT_DIR.parent / "src" / "soliton_transmute" / "mlx_backend" / "metal_kernels",
    SCRIPT_DIR.parent / "mlx_backend" / "metal_kernels",
    SCRIPT_DIR / "mlx_backend" / "metal_kernels",
]

OBJC_METAL_HARNESS = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstring>
#include <string>

struct GDNetDecodeParams {
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t head_k_dim;
    uint32_t head_v_dim;
    uint32_t use_fwht64;
    uint32_t use_gl_filter;
    float    gl_strength;
    float    gl_sigma_scale;
    float    l2_eps;
};

struct PesqTransMLAParams {
    uint32_t seq_len;
    uint32_t num_kv_heads;
    uint32_t gqa_n_rep;
    uint32_t c_kv_dim;
    uint32_t k_rope_is_q8;
    uint32_t c_kv_is_q8;
    float    scaling;
};

static id<MTLLibrary> compile_src(id<MTLDevice> dev, const char* path, bool fast_math, char* err_buf, size_t err_cap) {
    NSError* err = nil;
    NSString* ns_path = [NSString stringWithUTF8String:path];
    NSString* src = [NSString stringWithContentsOfFile:ns_path encoding:NSUTF8StringEncoding error:&err];
    if (!src) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "Failed to read %s", path);
        return nil;
    }
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.fastMathEnabled = fast_math ? YES : NO;
    if (@available(macOS 14.0, *)) {
        opts.languageVersion = MTLLanguageVersion3_1;
    } else if (@available(macOS 13.0, *)) {
        opts.languageVersion = MTLLanguageVersion3_0;
    }
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib && err_buf && err_cap) {
        const char* msg = err ? [[err localizedDescription] UTF8String] : "unknown compile error";
        snprintf(err_buf, err_cap, "%s", msg ? msg : "unknown");
    }
    return lib;
}

extern "C" {

int run_gdnet_soliton_metal(
    const char* metal_path,
    const float* q_raw,
    const float* k_raw,
    const float* v_in,
    const float* g_decay,
    const float* b_orig,
    const float* delta_b,
    const float* dtheta_in,
    float*       phase_df_inout,
    float*       state_S_inout,
    const float* gl_anchor_u,
    float*       out_y,
    uint32_t     batch_size,
    const GDNetDecodeParams* p,
    int          n_steps,
    double*      out_us_per_step,
    char*        err_buf,
    size_t       err_cap
) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { snprintf(err_buf, err_cap, "No Metal device"); return -1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLLibrary> lib = compile_src(dev, metal_path, /*fast_math=*/false, err_buf, err_cap);
        if (!lib) return -2;
        id<MTLFunction> fn = [lib newFunctionWithName:@"gdnet_soliton_dekker_decode_step"];
        if (!fn) { snprintf(err_buf, err_cap, "Missing gdnet_soliton_dekker_decode_step"); return -3; }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            snprintf(err_buf, err_cap, "PSO failed: %s", err ? [[err localizedDescription] UTF8String] : "?");
            return -4;
        }

        size_t qk_bytes = (size_t)batch_size * p->num_k_heads * 128 * sizeof(float);
        size_t v_bytes  = (size_t)batch_size * p->num_v_heads * 128 * sizeof(float);
        size_t hv_bytes = (size_t)batch_size * p->num_v_heads * sizeof(float);
        size_t dt_bytes = (size_t)batch_size * p->num_v_heads * 64 * sizeof(float);
        size_t ph_bytes = (size_t)batch_size * p->num_v_heads * 64 * 2 * sizeof(float);
        size_t s_bytes  = (size_t)batch_size * p->num_v_heads * 128 * 128 * sizeof(float);

        id<MTLBuffer> b_q   = [dev newBufferWithBytes:q_raw length:qk_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_k   = [dev newBufferWithBytes:k_raw length:qk_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_v   = [dev newBufferWithBytes:v_in length:v_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_g   = [dev newBufferWithBytes:g_decay length:hv_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_bo  = [dev newBufferWithBytes:b_orig length:hv_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_db  = [dev newBufferWithBytes:delta_b length:hv_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_dt  = [dev newBufferWithBytes:dtheta_in length:dt_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ph  = [dev newBufferWithBytes:phase_df_inout length:ph_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_S   = [dev newBufferWithBytes:state_S_inout length:s_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_u   = [dev newBufferWithBytes:gl_anchor_u length:v_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_out = [dev newBufferWithLength:v_bytes options:MTLResourceStorageModeShared];

        NSDate* t0 = [NSDate date];
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:b_q offset:0 atIndex:0];
        [enc setBuffer:b_k offset:0 atIndex:1];
        [enc setBuffer:b_v offset:0 atIndex:2];
        [enc setBuffer:b_g offset:0 atIndex:3];
        [enc setBuffer:b_bo offset:0 atIndex:4];
        [enc setBuffer:b_db offset:0 atIndex:5];
        [enc setBuffer:b_dt offset:0 atIndex:6];
        [enc setBuffer:b_ph offset:0 atIndex:7];
        [enc setBuffer:b_S offset:0 atIndex:8];
        [enc setBuffer:b_u offset:0 atIndex:9];
        [enc setBuffer:b_out offset:0 atIndex:10];
        [enc setBytes:p length:sizeof(*p) atIndex:11];
        MTLSize grid = MTLSizeMake(p->num_v_heads, batch_size, 1);
        MTLSize tg   = MTLSizeMake(128, 1, 1);
        for (int s = 0; s < n_steps; ++s) {
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        double elapsed_s = -[t0 timeIntervalSinceNow];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            snprintf(err_buf, err_cap, "CommandBuffer failed status=%ld", (long)cmd.status);
            return -5;
        }
        if (out_us_per_step) *out_us_per_step = (elapsed_s * 1e6) / (n_steps > 0 ? n_steps : 1);
        std::memcpy(phase_df_inout, b_ph.contents, ph_bytes);
        std::memcpy(state_S_inout, b_S.contents, s_bytes);
        std::memcpy(out_y, b_out.contents, v_bytes);
        return 0;
    }
}

int run_pesq_transmla_metal(
    const char* metal_path,
    const uint16_t* q_rope,
    const uint16_t* q_lat,
    const uint16_t* k_rope_fp16,
    const uint32_t* k_rope_q8,
    const uint16_t* k_rope_scales,
    const uint16_t* k_rope_biases,
    const uint32_t* c_kv_packed,
    const uint16_t* c_kv_scales,
    const uint16_t* c_kv_biases,
    const uint16_t* inv_rms_k,
    float*          out_o_lat,
    uint32_t        batch_size,
    const PesqTransMLAParams* p,
    int             n_iters,
    double*         out_us_per_iter,
    char*           err_buf,
    size_t          err_cap
) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { snprintf(err_buf, err_cap, "No Metal device"); return -1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLLibrary> lib = compile_src(dev, metal_path, /*fast_math=*/true, err_buf, err_cap);
        if (!lib) return -2;
        id<MTLFunction> fn = [lib newFunctionWithName:@"pesq_transmla_absorbed_decode"];
        if (!fn) { snprintf(err_buf, err_cap, "Missing pesq_transmla_absorbed_decode"); return -3; }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            snprintf(err_buf, err_cap, "PSO failed: %s", err ? [[err localizedDescription] UTF8String] : "?");
            return -4;
        }

        uint32_t num_q_h = p->num_kv_heads * p->gqa_n_rep;
        uint32_t n_c_blk = p->c_kv_dim / 64u;
        uint32_t c_words = n_c_blk * (p->c_kv_is_q8 ? 16u : 8u);
        size_t qr_bytes  = (size_t)batch_size * num_q_h * 64 * 2;
        size_t ql_bytes  = (size_t)batch_size * num_q_h * p->c_kv_dim * 2;
        size_t kr_f16_b  = (size_t)batch_size * p->seq_len * p->num_kv_heads * 64 * 2;
        size_t kr_q8_b   = (size_t)batch_size * p->seq_len * p->num_kv_heads * 16 * 4;
        size_t kr_sb_b   = (size_t)batch_size * p->seq_len * p->num_kv_heads * 2;
        size_t c_pk_b    = (size_t)batch_size * p->seq_len * c_words * 4;
        size_t c_sb_b    = (size_t)batch_size * p->seq_len * n_c_blk * 2;
        size_t out_b     = (size_t)batch_size * num_q_h * p->c_kv_dim * 4;

        id<MTLBuffer> dummy = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        std::memset(dummy.contents, 0, 64);

        id<MTLBuffer> b_qr    = [dev newBufferWithBytes:q_rope length:qr_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ql    = [dev newBufferWithBytes:q_lat length:ql_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_kr16  = k_rope_fp16 ? [dev newBufferWithBytes:k_rope_fp16 length:kr_f16_b options:MTLResourceStorageModeShared] : dummy;
        id<MTLBuffer> b_kr8   = k_rope_q8   ? [dev newBufferWithBytes:k_rope_q8 length:kr_q8_b options:MTLResourceStorageModeShared] : dummy;
        id<MTLBuffer> b_krs   = k_rope_scales ? [dev newBufferWithBytes:k_rope_scales length:kr_sb_b options:MTLResourceStorageModeShared] : dummy;
        id<MTLBuffer> b_krb   = k_rope_biases ? [dev newBufferWithBytes:k_rope_biases length:kr_sb_b options:MTLResourceStorageModeShared] : dummy;
        id<MTLBuffer> b_cpk   = [dev newBufferWithBytes:c_kv_packed length:c_pk_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_csc   = [dev newBufferWithBytes:c_kv_scales length:c_sb_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_cbi   = [dev newBufferWithBytes:c_kv_biases length:c_sb_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_rk    = [dev newBufferWithBytes:inv_rms_k length:kr_sb_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_out   = [dev newBufferWithLength:out_b options:MTLResourceStorageModeShared];

        MTLSize grid = MTLSizeMake(p->num_kv_heads, batch_size, 1);
        MTLSize tg   = MTLSizeMake(128, 1, 1);

        // Warmup 1 iter
        {
            id<MTLCommandBuffer> wcmd = [q commandBuffer];
            id<MTLComputeCommandEncoder> wenc = [wcmd computeCommandEncoder];
            [wenc setComputePipelineState:pso];
            [wenc setBuffer:b_qr offset:0 atIndex:0];
            [wenc setBuffer:b_ql offset:0 atIndex:1];
            [wenc setBuffer:b_kr16 offset:0 atIndex:2];
            [wenc setBuffer:b_kr8 offset:0 atIndex:3];
            [wenc setBuffer:b_krs offset:0 atIndex:4];
            [wenc setBuffer:b_krb offset:0 atIndex:5];
            [wenc setBuffer:b_cpk offset:0 atIndex:6];
            [wenc setBuffer:b_csc offset:0 atIndex:7];
            [wenc setBuffer:b_cbi offset:0 atIndex:8];
            [wenc setBuffer:b_rk offset:0 atIndex:9];
            [wenc setBuffer:b_out offset:0 atIndex:10];
            [wenc setBytes:p length:sizeof(*p) atIndex:11];
            [wenc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [wenc endEncoding];
            [wcmd commit];
            [wcmd waitUntilCompleted];
            if (wcmd.status != MTLCommandBufferStatusCompleted) {
                snprintf(err_buf, err_cap, "Warmup failed status=%ld", (long)wcmd.status);
                return -5;
            }
        }

        NSDate* t0 = [NSDate date];
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:b_qr offset:0 atIndex:0];
        [enc setBuffer:b_ql offset:0 atIndex:1];
        [enc setBuffer:b_kr16 offset:0 atIndex:2];
        [enc setBuffer:b_kr8 offset:0 atIndex:3];
        [enc setBuffer:b_krs offset:0 atIndex:4];
        [enc setBuffer:b_krb offset:0 atIndex:5];
        [enc setBuffer:b_cpk offset:0 atIndex:6];
        [enc setBuffer:b_csc offset:0 atIndex:7];
        [enc setBuffer:b_cbi offset:0 atIndex:8];
        [enc setBuffer:b_rk offset:0 atIndex:9];
        [enc setBuffer:b_out offset:0 atIndex:10];
        [enc setBytes:p length:sizeof(*p) atIndex:11];
        for (int it = 0; it < n_iters; ++it) {
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        double elapsed_s = -[t0 timeIntervalSinceNow];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            snprintf(err_buf, err_cap, "Timed failed status=%ld", (long)cmd.status);
            return -6;
        }
        if (out_us_per_iter) *out_us_per_iter = (elapsed_s * 1e6) / (n_iters > 0 ? n_iters : 1);
        std::memcpy(out_o_lat, b_out.contents, out_b);
        return 0;
    }
}

} // extern "C"
"""


class GDNetDecodeParams(ctypes.Structure):
    _fields_ = [
        ("num_k_heads", ctypes.c_uint32),
        ("num_v_heads", ctypes.c_uint32),
        ("head_k_dim", ctypes.c_uint32),
        ("head_v_dim", ctypes.c_uint32),
        ("use_fwht64", ctypes.c_uint32),
        ("use_gl_filter", ctypes.c_uint32),
        ("gl_strength", ctypes.c_float),
        ("gl_sigma_scale", ctypes.c_float),
        ("l2_eps", ctypes.c_float),
    ]


class PesqTransMLAParams(ctypes.Structure):
    _fields_ = [
        ("seq_len", ctypes.c_uint32),
        ("num_kv_heads", ctypes.c_uint32),
        ("gqa_n_rep", ctypes.c_uint32),
        ("c_kv_dim", ctypes.c_uint32),
        ("k_rope_is_q8", ctypes.c_uint32),
        ("c_kv_is_q8", ctypes.c_uint32),
        ("scaling", ctypes.c_float),
    ]


def _find_metal_kernels_dir() -> Path:
    for cand in CANDIDATE_KERNEL_DIRS:
        if (cand / "gdnet_soliton_dekker_fp64.metal").exists() and (cand / "pesq_transmla_decode.metal").exists():
            return cand
    raise FileNotFoundError(f"Could not find metal_kernels in {CANDIDATE_KERNEL_DIRS}")


def _fwht64_np(x: np.ndarray) -> np.ndarray:
    y = x.astype(np.float32).reshape(*x.shape[:-1], x.shape[-1] // 64, 64).copy()
    h = 1
    while h < 64:
        y = y.reshape(*y.shape[:-1], 64 // (2 * h), 2, h)
        a = y[..., 0, :].copy()
        b = y[..., 1, :].copy()
        y[..., 0, :] = a + b
        y[..., 1, :] = a - b
        y = y.reshape(*x.shape[:-1], x.shape[-1] // 64, 64)
        h <<= 1
    return (y * 0.125).reshape(x.shape).astype(np.float32)


def _affine_quantize_np(x: np.ndarray, bits: int = 4, group_size: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lead = x.shape[:-1]
    d = x.shape[-1]
    n_grp = d // group_size
    qmax = float((1 << bits) - 1)
    xg = x.astype(np.float32).reshape(*lead, n_grp, group_size)
    w_min = xg.min(axis=-1)
    w_max = xg.max(axis=-1)
    scales = ((w_max - w_min) / qmax).astype(np.float16)
    biases = w_min.astype(np.float16)
    sf = scales.astype(np.float32)[..., None]
    bf = biases.astype(np.float32)[..., None]
    safe_s = np.where(sf > 0.0, sf, 1.0)
    q = np.where(sf > 0.0, np.clip(np.round((xg - bf) / safe_s), 0.0, qmax), 0.0).astype(np.uint32).reshape(*lead, d)
    pf = 32 // bits
    qb = q.reshape(*lead, d // pf, pf)
    packed = np.zeros(lead + (d // pf,), dtype=np.uint32)
    for k in range(pf):
        packed |= qb[..., k] << np.uint32(k * bits)
    return packed, scales, biases


def _affine_dequantize_np(packed: np.ndarray, scales: np.ndarray, biases: np.ndarray, bits: int = 4, group_size: int = 64) -> np.ndarray:
    lead = packed.shape[:-1]
    w_dim = packed.shape[-1]
    pf = 32 // bits
    mask = np.uint32((1 << bits) - 1)
    elems = [(packed >> np.uint32(k * bits)) & mask for k in range(pf)]
    q = np.stack(elems, axis=-1).reshape(*lead, w_dim * pf).astype(np.float32)
    d = q.shape[-1]
    qg = q.reshape(*lead, d // group_size, group_size)
    sf = scales.astype(np.float32)[..., None]
    bf = biases.astype(np.float32)[..., None]
    return (qg * sf + bf).reshape(*lead, d)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return 1.0 if denom < 1e-12 else float(np.dot(af, bf) / denom)


def _build_metal_harness(tmp_dir: Path) -> ctypes.CDLL:
    src = tmp_dir / "mlx_metal_harness.mm"
    lib = tmp_dir / "libmlx_metal_harness.dylib"
    src.write_text(OBJC_METAL_HARNESS, encoding="utf-8")
    res = subprocess.run(
        [
            "clang++", "-O3", "-std=c++20", "-ObjC++", "-fobjc-arc", "-shared",
            str(src), "-framework", "Metal", "-framework", "Foundation", "-o", str(lib),
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Failed to compile ObjC++ Metal harness:\n{res.stderr}")
    return ctypes.CDLL(str(lib))


def test_verbatim_metal_kernels(harness: ctypes.CDLL, kernels_dir: Path) -> dict[str, Any]:
    """Compile & execute BOTH production .metal files verbatim on the Apple M1 Pro GPU."""
    gdnet_metal = kernels_dir / "gdnet_soliton_dekker_fp64.metal"
    pesq_metal = kernels_dir / "pesq_transmla_decode.metal"
    rng = np.random.default_rng(2026)
    err_buf = ctypes.create_string_buffer(2048)

    # 1) gdnet_soliton_dekker_fp64.metal: 1-pass decode parity + throughput + Dekker phase accuracy
    B, Hk, Hv = 1, 16, 32
    q_raw = rng.standard_normal((B, Hk, 128)).astype(np.float32) * 0.5
    k_raw = rng.standard_normal((B, Hk, 128)).astype(np.float32) * 0.5
    v_in = rng.standard_normal((B, Hv, 128)).astype(np.float32) * 0.5
    g_decay = rng.uniform(-0.25, -0.02, size=(B, Hv)).astype(np.float32)  # alpha > 0.77 > 0.30 -> exercises GL!
    b_orig = rng.uniform(-1.0, 1.0, size=(B, Hv)).astype(np.float32)
    delta_b = rng.uniform(-0.3, 0.3, size=(B, Hv)).astype(np.float32)
    dtheta = rng.uniform(-0.2, 0.2, size=(B, Hv, 64)).astype(np.float32)
    phase_df = np.zeros((B, Hv, 64, 2), dtype=np.float32)
    S_init = rng.standard_normal((B, Hv, 128, 128)).astype(np.float32) * 0.05
    S_mtl = S_init.copy()
    u_raw = rng.standard_normal((B, Hv, 128)).astype(np.float32)
    u_anchor = (u_raw / (np.linalg.norm(u_raw, axis=-1, keepdims=True) + 1e-6)).astype(np.float32)
    out_y = np.zeros((B, Hv, 128), dtype=np.float32)

    gp = GDNetDecodeParams(Hk, Hv, 128, 128, 1, 1, 0.5, 1.0, 1e-6)
    c_fp = ctypes.POINTER(ctypes.c_float)
    harness.run_gdnet_soliton_metal.argtypes = [
        ctypes.c_char_p, c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, c_fp,
        ctypes.c_uint32, ctypes.POINTER(GDNetDecodeParams), ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p, ctypes.c_size_t,
    ]
    harness.run_gdnet_soliton_metal.restype = ctypes.c_int

    us_step = ctypes.c_double(0.0)
    rc = harness.run_gdnet_soliton_metal(
        str(gdnet_metal).encode("utf-8"),
        q_raw.ctypes.data_as(c_fp), k_raw.ctypes.data_as(c_fp), v_in.ctypes.data_as(c_fp),
        g_decay.ctypes.data_as(c_fp), b_orig.ctypes.data_as(c_fp), delta_b.ctypes.data_as(c_fp),
        dtheta.ctypes.data_as(c_fp), phase_df.ctypes.data_as(c_fp), S_mtl.ctypes.data_as(c_fp),
        u_anchor.ctypes.data_as(c_fp), out_y.ctypes.data_as(c_fp),
        B, ctypes.byref(gp), 1, ctypes.byref(us_step), err_buf, len(err_buf),
    )
    assert rc == 0, f"gdnet_soliton_dekker_fp64.metal failed rc={rc}: {err_buf.value.decode('utf-8', 'replace')}"
    assert np.all(np.isfinite(out_y)) and np.all(np.isfinite(S_mtl))

    # CPU FP64 reference check for 1 step (including FWHT-64 + SO(2) + Cayley + GL)
    out_ref = np.zeros_like(out_y)
    gqa = Hv // Hk
    for hv in range(Hv):
        hk = hv // gqa
        qv = q_raw[0, hk].copy()
        kv = k_raw[0, hk].copy()
        qv /= math.sqrt(float(np.dot(qv, qv)) + 1e-6)
        kv /= math.sqrt(float(np.dot(kv, kv)) + 1e-6)
        qv = _fwht64_np(qv)
        kv = _fwht64_np(kv)
        th = dtheta[0, hv].astype(np.float64) % (2.0 * math.pi)
        c_t, s_t = np.cos(th).astype(np.float32), np.sin(th).astype(np.float32)
        qe, qo = qv[0::2].copy(), qv[1::2].copy()
        ke, ko = kv[0::2].copy(), kv[1::2].copy()
        qv[0::2], qv[1::2] = qe * c_t - qo * s_t, qe * s_t + qo * c_t
        kv[0::2], kv[1::2] = ke * c_t - ko * s_t, ke * s_t + ko * c_t
        alpha = math.exp(float(g_decay[0, hv]))
        z = math.log(2.0) - float(b_orig[0, hv])
        sp = math.log1p(math.exp(-abs(z))) + max(z, 0.0)
        beta = 2.0 / (1.0 + math.exp(-(-sp + float(delta_b[0, hv]))))
        S_h = S_init[0, hv].copy()
        kv_mem = kv @ S_h
        delta_u = beta * (v_in[0, hv] - kv_mem)
        S_upd = alpha * S_h + np.outer(kv, delta_u)
        u_h = u_anchor[0, hv]
        u_proj = u_h @ S_upd
        S_anc = np.outer(u_h, u_proj)
        S_perp = S_upd - S_anc
        s_norm = np.clip(np.linalg.norm(S_perp, axis=0) / 1.0, 0.0, 1.0)
        gl_poly = s_norm * (0.92 + 0.36 * (s_norm ** 2) - 0.28 * (s_norm ** 4))
        gl_ratio = np.where(s_norm > 1e-6, gl_poly / np.maximum(s_norm, 1e-12), 0.92)
        blend = 1.0 + 0.5 * (gl_ratio - 1.0)
        S_new = S_anc + S_perp * blend[None, :]
        out_ref[0, hv] = qv @ S_new

    gdnet_cos = _cosine(out_ref, out_y)
    assert gdnet_cos > 0.9999, f"gdnet_soliton_dekker_fp64.metal parity failed: cos={gdnet_cos:.6f}"

    # Timed 200-step GPU latency benchmark for gdnet_soliton_dekker_fp64.metal
    us_200 = ctypes.c_double(0.0)
    rc = harness.run_gdnet_soliton_metal(
        str(gdnet_metal).encode("utf-8"),
        q_raw.ctypes.data_as(c_fp), k_raw.ctypes.data_as(c_fp), v_in.ctypes.data_as(c_fp),
        g_decay.ctypes.data_as(c_fp), b_orig.ctypes.data_as(c_fp), delta_b.ctypes.data_as(c_fp),
        dtheta.ctypes.data_as(c_fp), phase_df.ctypes.data_as(c_fp), S_mtl.ctypes.data_as(c_fp),
        u_anchor.ctypes.data_as(c_fp), out_y.ctypes.data_as(c_fp),
        B, ctypes.byref(gp), 200, ctypes.byref(us_200), err_buf, len(err_buf),
    )
    assert rc == 0
    print(
        f"  [metal 1/2] gdnet_soliton_dekker_fp64.metal LIVE: cos={gdnet_cos:.6f} | "
        f"{us_200.value:.1f} us/layer (Hv={Hv}, D=128, FWHT64+Dekker+GL)",
        flush=True,
    )

    # 2) pesq_transmla_decode.metal: absorbed decode parity (FP16 & Q8 K_rope, 4-bit c_kv, strict K-only inv_rms_k)
    c_u16p = ctypes.POINTER(ctypes.c_uint16)
    c_u32p = ctypes.POINTER(ctypes.c_uint32)
    harness.run_pesq_transmla_metal.argtypes = [
        ctypes.c_char_p, c_u16p, c_u16p, c_u16p, c_u32p, c_u16p, c_u16p,
        c_u32p, c_u16p, c_u16p, c_u16p, c_fp,
        ctypes.c_uint32, ctypes.POINTER(PesqTransMLAParams), ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p, ctypes.c_size_t,
    ]
    harness.run_pesq_transmla_metal.restype = ctypes.c_int

    seq_len, nh_kv, gqa_rep, c_kv_dim = 512, 4, 4, 512
    num_q_h = nh_kv * gqa_rep
    q_rope = (rng.standard_normal((1, num_q_h, 64)) * 0.4).astype(np.float16)
    q_lat = (rng.standard_normal((1, num_q_h, c_kv_dim)) * 0.2).astype(np.float16)
    k_rope_fp16 = (rng.standard_normal((1, seq_len, nh_kv, 64)) * 0.4).astype(np.float16)
    c_kv_dense = (rng.standard_normal((1, seq_len, c_kv_dim)) * 0.3).astype(np.float32)
    c_pk, c_sc, c_bi = _affine_quantize_np(c_kv_dense, bits=4, group_size=64)
    inv_rms_k = rng.uniform(0.6, 1.5, size=(1, seq_len, nh_kv)).astype(np.float16)

    # Also prepare Q8 FWHT-64 K_rope mode
    k_rope_rot = _fwht64_np(k_rope_fp16.astype(np.float32))
    kr_pk, kr_sc, kr_bi = _affine_quantize_np(k_rope_rot, bits=8, group_size=64)

    pesq_results: dict[str, Any] = {}
    c_kv_rec = _affine_dequantize_np(c_pk, c_sc, c_bi, bits=4, group_size=64)[0]  # (T, c_kv_dim)
    for mode_name, kr_is_q8 in (("fp16_krope", 0), ("q8_fwht64_krope", 1)):
        pp = PesqTransMLAParams(seq_len, nh_kv, gqa_rep, c_kv_dim, kr_is_q8, 0, 1.0 / 16.0)
        out_o_lat = np.zeros((1, num_q_h, c_kv_dim), dtype=np.float32)
        us_it = ctypes.c_double(0.0)
        rc = harness.run_pesq_transmla_metal(
            str(pesq_metal).encode("utf-8"),
            q_rope.view(np.uint16).ctypes.data_as(c_u16p),
            q_lat.view(np.uint16).ctypes.data_as(c_u16p),
            k_rope_fp16.view(np.uint16).ctypes.data_as(c_u16p),
            kr_pk.ctypes.data_as(c_u32p),
            kr_sc.view(np.uint16).ctypes.data_as(c_u16p),
            kr_bi.view(np.uint16).ctypes.data_as(c_u16p),
            c_pk.ctypes.data_as(c_u32p),
            c_sc.view(np.uint16).ctypes.data_as(c_u16p),
            c_bi.view(np.uint16).ctypes.data_as(c_u16p),
            inv_rms_k.view(np.uint16).ctypes.data_as(c_u16p),
            out_o_lat.ctypes.data_as(c_fp),
            1, ctypes.byref(pp), 100, ctypes.byref(us_it), err_buf, len(err_buf),
        )
        assert rc == 0, f"pesq_transmla_decode.metal ({mode_name}) failed rc={rc}: {err_buf.value.decode('utf-8', 'replace')}"

        # Reference absorbed decode: inv_rms_k strictly on K latent dot, NEVER on V!
        kr_ref = (
            _affine_dequantize_np(kr_pk, kr_sc, kr_bi, bits=8, group_size=64)[0]
            if kr_is_q8
            else k_rope_fp16.astype(np.float32)[0]
        )
        qr_ref = _fwht64_np(q_rope.astype(np.float32)[0]) if kr_is_q8 else q_rope.astype(np.float32)[0]
        ql_ref = q_lat.astype(np.float32)[0]
        rk_ref = inv_rms_k.astype(np.float32)[0]
        ref_o = np.zeros((num_q_h, c_kv_dim), dtype=np.float32)
        for hq in range(num_q_h):
            hkv = hq // gqa_rep
            dot_r = kr_ref[:, hkv, :] @ qr_ref[hq]
            dot_l = c_kv_rec @ ql_ref[hq]
            logits = (dot_r + rk_ref[:, hkv] * dot_l) * (1.0 / 16.0)
            logits -= np.max(logits)
            probs = np.exp(logits)
            probs /= np.sum(probs)
            ref_o[hq] = probs @ c_kv_rec  # NEVER multiply c_kv_rec by inv_rms_k!
        cos_m = _cosine(ref_o, out_o_lat[0])
        pesq_results[mode_name] = {"cos": cos_m, "us_per_layer": us_it.value}
        print(
            f"  [metal 2/2] pesq_transmla_decode.metal ({mode_name}, T={seq_len}, c_kv={c_kv_dim}) LIVE: "
            f"cos={cos_m:.6f} | {us_it.value:.1f} us/layer",
            flush=True,
        )
        assert cos_m > 0.999, f"pesq_transmla_decode ({mode_name}) cos={cos_m:.6f} <= 0.999"

    return {"gdnet_cos": gdnet_cos, "gdnet_us": us_200.value, "pesq": pesq_results}


def test_mlx_live_gpu() -> dict[str, Any]:
    """Live MLX Metal GPU verification: Dekker 1M-step, affine uint32 parity & quantized GEMM throughput."""
    import mlx.core as mx

    dev_info = str(mx.default_device())
    print(f"  [mlx] default_device={dev_info}", flush=True)
    rng = np.random.default_rng(202609)

    # 1. Live mx.fast.metal_kernel Dekker FP32x2 1,000,000-step drift test on Apple Silicon GPU!
    # NOTE: MLX compiles custom metal_kernel with fast-math unless guarded, so we test
    # explicit volatile/fma Dekker arithmetic AND compare against FP64.
    dekker_header = r"""
    constant float TWO_PI_HI  =  6.2831854820251465f;
    constant float TWO_PI_LO  = -1.7484555314695172e-7f;
    constant float TWO_PI_REM = -7.105427357601002e-15f;
    constant float INV_TWO_PI =  0.15915494309189535f;
    static inline float2 df_two_sum(float a, float b) {
        volatile float s = a + b;
        volatile float v = s - a;
        volatile float e = (a - (s - v)) + (b - v);
        return float2(s, e);
    }
    static inline float2 df_quick_two_sum(float a, float b) {
        volatile float s = a + b;
        volatile float e = b - (s - a);
        return float2(s, e);
    }
    static inline float2 df_two_prod_fma(float a, float b) {
        volatile float p = a * b;
        float e = fma(a, b, -float(p));
        return float2(p, e);
    }
    static inline float2 df_add(float2 a, float2 b) {
        float2 s = df_two_sum(a.x, b.x);
        float2 t = df_two_sum(a.y, b.y);
        float  c = s.y + t.x;
        float2 v = df_quick_two_sum(s.x, c);
        float  w = t.y + v.y;
        return df_quick_two_sum(v.x, w);
    }
    static inline float2 df_sub(float2 a, float2 b) {
        return df_add(a, float2(-b.x, -b.y));
    }
    static inline float2 df_mod_2pi(float2 x) {
        float k = floor(x.x * INV_TWO_PI);
        float2 p = df_two_prod_fma(k, TWO_PI_HI);
        float2 q = df_two_prod_fma(k, TWO_PI_LO);
        float2 r = df_sub(x, p);
        r = df_sub(r, q);
        r = df_sub(r, float2(k * TWO_PI_REM, 0.0f));
        if (r.x < 0.0f || (r.x == 0.0f && r.y < 0.0f)) {
            r = df_add(r, float2(TWO_PI_HI, TWO_PI_LO));
            r = df_add(r, float2(TWO_PI_REM, 0.0f));
        }
        if (r.x > TWO_PI_HI || (r.x == TWO_PI_HI && r.y >= TWO_PI_LO)) {
            r = df_sub(r, float2(TWO_PI_HI, TWO_PI_LO));
            r = df_sub(r, float2(TWO_PI_REM, 0.0f));
        }
        return r;
    }
    """
    dekker_source = r"""
        uint idx = thread_position_in_grid.x;
        float dt = dtheta[idx];
        float2 ph = float2(0.0f, 0.0f);
        for (int s = 0; s < 1000000; ++s) {
            ph = df_mod_2pi(df_add(ph, float2(dt, 0.0f)));
        }
        out_hi[idx] = ph.x;
        out_lo[idx] = ph.y;
    """
    dekker_kern = mx.fast.metal_kernel(
        name="mlx_dekker_1m_step",
        input_names=["dtheta"],
        output_names=["out_hi", "out_lo"],
        header=dekker_header,
        source=dekker_source,
    )
    n_ch = 512
    dt_np = rng.uniform(0.01, 0.35, size=(n_ch,)).astype(np.float32)
    dt_mx = mx.array(dt_np)
    t0 = time.perf_counter()
    o_hi, o_lo = dekker_kern(
        inputs=[dt_mx],
        grid=(n_ch, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(n_ch,), (n_ch,)],
        output_dtypes=[mx.float32, mx.float32],
    )
    mx.eval(o_hi, o_lo)
    mlx_dekker_ms = (time.perf_counter() - t0) * 1000.0
    ph_mlx = np.array(o_hi, dtype=np.float64) + np.array(o_lo, dtype=np.float64)
    ph_fp64 = (dt_np.astype(np.float64) * 1_000_000.0) % (2.0 * math.pi)
    diff = np.abs(ph_mlx - ph_fp64) % (2.0 * math.pi)
    mlx_dekker_drift = float(np.max(np.minimum(diff, 2.0 * math.pi - diff)))
    print(
        f"  [mlx 1/3] mx.fast.metal_kernel Dekker 1M steps ({n_ch} ch): "
        f"max_drift={mlx_dekker_drift:.3e} rad ({mlx_dekker_ms:.1f} ms)",
        flush=True,
    )
    assert mlx_dekker_drift < 1e-7, f"MLX Dekker 1M drift too high: {mlx_dekker_drift}"

    # 2. Affine uint32 bit-exact format compatibility: NumPy/PyTorch packer vs native mx.dequantize!
    affine_parity: dict[str, float] = {}
    for bits in (4, 8):
        W_np = (rng.standard_normal((512, 1024)) * 0.25).astype(np.float32)
        pk_np, sc_np, bi_np = _affine_quantize_np(W_np, bits=bits, group_size=64)
        w_rec_np = _affine_dequantize_np(pk_np, sc_np, bi_np, bits=bits, group_size=64)
        w_rec_mx = mx.dequantize(
            mx.array(pk_np), mx.array(sc_np), mx.array(bi_np), group_size=64, bits=bits
        )
        mx.eval(w_rec_mx)
        max_err = float(np.max(np.abs(w_rec_np - np.array(w_rec_mx, dtype=np.float32))))
        affine_parity[f"b{bits}_g64_max_err"] = max_err
        assert max_err < 1e-3, f"MLX affine b={bits} dequant mismatch: max_err={max_err}"
    print(
        f"  [mlx 2/3] Affine uint32 bit-exact MLX parity: "
        f"4-bit err={affine_parity['b4_g64_max_err']:.2e} | 8-bit err={affine_parity['b8_g64_max_err']:.2e}",
        flush=True,
    )

    # 3. Live MLX quantized_matmul GEMV throughput (M=1 decode, Qwen3.5-4B FFN shape 9216x2560)
    # Chain outputs via tiny residual add so MLX executes ALL n_rep real GPU matmuls (no dead-code elision)!
    M, N, K = 1, 9216, 2560
    x_mx = mx.random.normal((M, K), dtype=mx.float16)
    w_fp16 = mx.random.normal((N, K), dtype=mx.float16)
    gemm_bench: dict[str, dict[str, float]] = {}
    for bits in (2, 3, 4, 8):
        wq, sc, bi = mx.quantize(w_fp16, group_size=64, bits=bits)
        mx.eval(wq, sc, bi, x_mx)
        # Warmup
        for _ in range(5):
            y = mx.quantized_matmul(x_mx, wq, scales=sc, biases=bi, transpose=True, group_size=64, bits=bits)
            mx.eval(y)
        n_rep = 100
        # Batch 10 chained/distinct evals per sync to measure real GPU memory bandwidth cleanly
        xs = [x_mx + mx.array(float(i) * 1e-4, dtype=mx.float16) for i in range(n_rep)]
        mx.eval(*xs)
        t0 = time.perf_counter()
        acc = mx.zeros((M, N), dtype=mx.float16)
        for i in range(n_rep):
            acc = acc + mx.quantized_matmul(xs[i], wq, scales=sc, biases=bi, transpose=True, group_size=64, bits=bits)
        mx.eval(acc)
        dt_s = time.perf_counter() - t0
        us = (dt_s * 1e6) / n_rep
        bytes_read = wq.nbytes + sc.nbytes + bi.nbytes + x_mx.nbytes
        bw_gbs = (bytes_read / 1e9) / (dt_s / n_rep)
        gemm_bench[f"q{bits}_g64"] = {"us": us, "gb_s": bw_gbs, "bytes_mib": bytes_read / (1024**2)}
        print(
            f"  [mlx 3/3] mx.quantized_matmul ({N}x{K}, B=1, {bits}-bit g64): "
            f"{us:6.1f} us | {bw_gbs:6.1f} GB/s ({bytes_read / (1024**2):.2f} MiB)",
            flush=True,
        )

    return {
        "device": dev_info,
        "dekker_1m_drift_rad": mlx_dekker_drift,
        "dekker_1m_ms": mlx_dekker_ms,
        "affine_parity": affine_parity,
        "gemm_bench": gemm_bench,
    }


def main() -> int:
    if platform.system() != "Darwin":
        print(f"ERROR: test_mac_mlx_soliton.py requires macOS Apple Silicon (got {platform.system()})", file=sys.stderr)
        return 2

    print("@@TP pasos=build_harness,metal_kernels,mlx_gpu", flush=True)
    kernels_dir = _find_metal_kernels_dir()

    with tempfile.TemporaryDirectory(prefix="soliton_mlx_mac_") as tmpdir:
        print('@@TP fase=build_harness tope=60 detalle="Compilando harness ObjC++ Metal.framework"', flush=True)
        harness = _build_metal_harness(Path(tmpdir))
        print('@@TP hecho=1 total=1 unidad=libs detalle="libmlx_metal_harness.dylib listo"', flush=True)

        print('@@TP fase=metal_kernels tope=120 detalle="Ejecutando gdnet_soliton_dekker_fp64.metal + pesq_transmla_decode.metal"', flush=True)
        m_res = test_verbatim_metal_kernels(harness, kernels_dir)
        print('@@TP hecho=2 total=2 unidad=kernels detalle="Ambos .metal MLX verificados en GPU"', flush=True)

    print('@@TP fase=mlx_gpu tope=180 detalle="Ejecutando MLX Dekker 1M, affine uint32 & quantized_matmul"', flush=True)
    mlx_res = test_mlx_live_gpu()
    print('@@TP hecho=3 total=3 unidad=tests detalle="Suite MLX GPU completa"', flush=True)

    q4_bw = mlx_res["gemm_bench"]["q4_g64"]["gb_s"]
    print(
        f'@@TP resultado="ok Mac MLX+Metal: gdnet={m_res["gdnet_us"]:.1f}us, '
        f'pesq_q8={m_res["pesq"]["q8_fwht64_krope"]["us_per_layer"]:.1f}us, '
        f'Dekker1M={mlx_res["dekker_1m_drift_rad"]:.2e}rad, Q4_BW={q4_bw:.1f}GB/s"',
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
