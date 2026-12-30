"""CPU checks of the files both exporters write for codi-engine (needs codi-engine: CODI_ENGINE_DIR or a sibling checkout)."""

from __future__ import annotations

import importlib.util
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
CODI = Path(os.environ.get("CODI_ENGINE_DIR") or ROOT.parent / "codi-engine")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(CODI / "python"), str(CODI)]
user_site = Path.home() / ".local" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
if user_site.is_dir() and str(user_site) not in sys.path:
    sys.path.append(str(user_site))

pytest.importorskip("xxhash")
if not (CODI / "tools" / "train" / "superkv.py").is_file():
    pytest.skip(f"no Super-KV codi-engine in {CODI}", allow_module_level=True)

import exportar_27b_12gb_superkv as exp27  # noqa: E402
import exportar_4b_soliton_vl_fullstack as exp4  # noqa: E402
from codi_dev.format_io import BacodiFile  # noqa: E402
from codi_dev.soliton_exporter import (  # noqa: E402
    FLAG_PREPACKED_IMMA_TILE16,
    FLAG_PREPACKED_W4_P,
    FLAG_SOLITON_CORE,
    SolitonBacodiReader,
    SolitonDtype,
)

NATIVE_FLAGS = FLAG_SOLITON_CORE | FLAG_PREPACKED_IMMA_TILE16 | FLAG_PREPACKED_W4_P


def _read_atnw8(path: Path) -> dict[int, np.ndarray]:
    """{layer: [W_uk; W_uv]} dequantized, with the 16-byte blocks of each row back in channel order."""
    raw, n = path.read_bytes(), 1792 * 768
    magic, count, zero = struct.unpack_from("<8sII", raw)
    size = 64 + n + 1792 * 4
    assert (magic, zero, len(raw)) == (b"ATNW8\0\0\0", 0, 16 + count * size)
    out = {}
    for off in range(16, len(raw), size):
        q = np.frombuffer(raw, np.int8, n, off + 64).reshape(1792, 48, 16)
        scale = np.frombuffer(raw, "<f4", 1792, off + 64 + n)
        rows = np.stack([q[r, np.arange(48) ^ (r & 7)].reshape(-1) for r in range(1792)])
        out[struct.unpack_from("<I", raw, off)[0]] = rows * scale[:, None]
    return out


def _assert_atnw8_matches(bacodi: Path, layers: list[int]) -> None:
    got = _read_atnw8(Path(f"{bacodi}.atnw8"))
    assert sorted(got) == layers
    with BacodiFile(bacodi) as bf:
        for l in layers:
            want = np.concatenate([
                np.frombuffer(bf.get_tensor_view(f"layers.{l}.attn.{t}"), "<f2").reshape(-1, 768) for t in ("w_uk_rot", "w_uv_rot")
            ]).astype("f4")
            step = np.abs(want).max(1, keepdims=True) / 127
            assert float((np.abs(got[l] - want) / step).max()) < 0.501


def test_27b_smoke_run_ends_in_native_layouts(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert exp27.main(["--smoke-test", "--out-dir", str(tmp_path)]) == 0
    with SolitonBacodiReader(tmp_path / "smoke_test.bacodi") as r:
        assert r.header.flags == NATIVE_FLAGS
        entries = {e.name: e for e in r.entries}
        assert r.manifest["prepacked_w4_p"] and not r.manifest["prepacked_w2e8_v5"]
    dtypes = {e.dtype for e in entries.values()}
    assert {SolitonDtype.W2_E8_SVD32_G64_Q, SolitonDtype.W3_LLOYD_G64_S4, SolitonDtype.W4_SYM_G64} <= dtypes
    assert not {SolitonDtype.W2_E8_SVD32_G64, SolitonDtype.W3_LLOYD_G64} & dtypes
    assert not (tmp_path / "smoke_test.bacodi.atnw8").exists()  # c_kv=128: the engine only reads it at 768


def test_27b_smoke_run_with_the_signed_quantizer(tmp_path, monkeypatch):
    from codi_dev import quant
    from soliton_transmute.perfiles import vl_fullstack_27b as full

    if "signed" not in getattr(quant, "W4_QUANTIZERS", ()):
        pytest.skip(f"{CODI} has no signed quantizer")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    used, wrapped = {}, full._quant_v3_w4_ragptq

    def spy(name, *a, **k):
        r = wrapped(name, *a, **k)
        used[name] = r[1].float()
        return r

    monkeypatch.setattr(full, "_quant_v3_w4_ragptq", spy)
    assert exp27.main(["--smoke-test", "--w4-quantizer", "signed", "--out-dir", str(tmp_path)]) == 0
    from codi_dev.soliton_exporter import repack_w4_p_to_canonical

    signs, checked = [], 0
    with SolitonBacodiReader(tmp_path / "smoke_test.bacodi") as r:
        for e in r.entries:
            if e.dtype != SolitonDtype.W4_SYM_G64:
                continue
            rows, n = e.shape[:2]
            q = np.frombuffer(r.get_tensor_view(e.name), "u1").reshape(rows, n // 2)
            s = np.frombuffer(r.get_scale_view(e.name), "<f2").reshape(rows, n // 64)
            signs.append(s.min())
            if e.name.endswith("attn.w_q_kr_dkv"):  # what the file holds is what the student used
                q, s = repack_w4_p_to_canonical(q, s)
                got = quant.unpack_tensor(q.tobytes(), s.tobytes(), (rows, n), quant.Dtype.W4_SYM_G64).float()
                want = next(w for k, w in used.items() if f"layers.{e.name.split('.')[1]}.self_attn.w_q_kr_dkv" in k)
                assert torch.equal(got, want)
                checked += 1
    assert checked and max(signs) < 0
    with pytest.raises(SystemExit):
        exp27.main(["--smoke-test", "--w4-quantizer", "signed", "--no-nativo", "--out-dir", str(tmp_path / "x")])


def _tiny_27b_checkpoint(path: Path) -> None:
    """3 GDN + 1 absorbed-KV attention layer with 4 KV heads of 256 and c_kv=768, all weights in BF16."""
    gen, h, inter = torch.Generator().manual_seed(0), 256, 512
    types = ["linear_attention"] * 3 + ["full_attention"]
    cfg = dict(
        num_hidden_layers=4, hidden_size=h, intermediate_size=inter, vocab_size=128, num_attention_heads=4, num_key_value_heads=4,
        head_dim=256, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64, linear_value_head_dim=64,
        linear_conv_kernel_dim=4, rms_norm_eps=1e-6, layer_types=types, mla_c_kv_dim=768, swa_zone1_layers=[3], swa_window=4096,
        rope_parameters={"rope_theta": 1e7, "partial_rotary_factor": 0.25},
    )
    shapes = {"model.embed_tokens.weight": (128, h), "lm_head.weight": (128, h), "model.norm.weight": (h,)}
    for l, kind in enumerate(types):
        p = f"model.layers.{l}."
        shapes |= {p + "input_layernorm.weight": (h,), p + "post_attention_layernorm.weight": (h,)}
        shapes |= {p + f"mlp.{n}.weight": s for n, s in (("gate_proj", (inter, h)), ("up_proj", (inter, h)), ("down_proj", (h, inter)))}
        if kind == "linear_attention":
            sub, dims = "linear_attn.", {
                "in_proj_qkv.weight": (512, h), "in_proj_z.weight": (256, h), "in_proj_a.weight": (4, h), "in_proj_b.weight": (4, h),
                "out_proj.weight": (h, 256), "conv1d.weight": (512, 1, 4), "A_log": (4,), "dt_bias": (4,), "norm.weight": (64,),
            }
        else:
            sub, dims = "self_attn.", {
                "q_proj.weight": (2048, h), "W_kr.weight": (256, h), "W_dkv.weight": (768, h), "W_uk.weight": (768, 768),
                "W_uv.weight": (1024, 768), "o_proj.weight": (h, 1024), "q_norm.weight": (256,), "k_norm.weight": (256,),
            }
        shapes |= {p + sub + n: s for n, s in dims.items()}
    save_file({k: 0.1 * torch.randn(s, generator=gen).to(torch.bfloat16) for k, s in shapes.items()}, str(path / "m.safetensors"))
    (path / "config.json").write_text(json.dumps(cfg))
    (path / "quant_v3_manifest.json").write_text("{}")
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(shapes, "m.safetensors")}))


def test_27b_pack_writes_atnw8(tmp_path):
    _tiny_27b_checkpoint(tmp_path)
    out = tmp_path / "m.bacodi"
    res = exp27._pack_12gb_bacodi(tmp_path, out, min_free_disk_gb=0.0, phase_name=None)
    assert res["atnw8_layers"] == [3]
    _assert_atnw8_matches(out, [3])
    assert not list(tmp_path.glob("*.tmp*"))


def test_4b_codi_superkv_writes_the_whole_set(tmp_path):
    pytest.importorskip("accelerate")  # transformers needs it for the device_map that prepare-base uses
    from codi_runtime.hub import paired_hf_base

    spec = importlib.util.spec_from_file_location("_codi_superkv_base", CODI / "tests" / "test_superkv_base.py")
    codi_tests = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(codi_tests)

    codi_tests.save_tiny_model(tmp_path / "hf")
    texts = codi_tests.write_texts(tmp_path)
    out = tmp_path / "out"
    assert exp4.main([
        "--quant", "codi_superkv", "--model-dir", str(tmp_path / "hf"), "--out-dir", str(out), "--calib-jsonl", str(texts[0]),
        "--prepare-base-args", "--device", "cpu", "--superkv-steps", "1", "--n-calib", "2", "--vocab-max", "0", "--model-prefix", "b",
    ]) == 0
    bacodi = out / "b-w4_lm8_g64p_superkv.bacodi"
    assert paired_hf_base(bacodi) == (str(out / "base_superkv"), "")
    assert (out / "base_superkv" / "superkv.safetensors").is_file()
    with BacodiFile(bacodi) as bf:
        assert bf.manifest["profile"] == "w4_lm8_g64p_superkv" and bf.manifest["mla_c_kv_dim"] == 768
        assert int(bf.header.flags) & NATIVE_FLAGS == NATIVE_FLAGS
    _assert_atnw8_matches(bacodi, [3])


@pytest.mark.parametrize("argv", [
    ["--quant", "codi_superkv", "--dry-run"],
    ["--quant", "codi_superkv", "--mla-c-kv-dim", "512"],
    ["--quant", "soliton_v3", "--prepare-base-args", "--device", "cpu"],
])
def test_4b_rejects_options_that_do_not_apply(argv):
    with pytest.raises(SystemExit):
        exp4._parse_args(argv)
