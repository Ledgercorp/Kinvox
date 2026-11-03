"""On-device feasibility benchmarks for countermeasure candidates (CPU proxy for mobile).

    python -m kinvox_ml.p6.mobile all   -> docs/eval/phase6/mobile.json

For each backbone (+ the small head): parameters, fp32 / int8 / int4 sizes, ONNX Runtime
latency per 2 s window with 1 and 4 threads, peak RSS in an isolated subprocess, and export
feasibility: ONNX (run with ONNX Runtime), Core ML conversion (coremltools, conversion only; no
Apple hardware here), torch.export (the ExecuTorch entry point).
No Apple Silicon or phone is available in this environment: latency numbers are x86 CPU proxies
and are labelled as such.
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from ..registry import BACKEND

DOCS = BACKEND.parent / "docs" / "eval" / "phase6"
ASR = BACKEND / "models" / "asr"


def _mb(p: Path) -> float:
    return round(Path(p).stat().st_size / 1e6, 2)


def _ort_latency(path: Path, feed: dict, threads: int, reps: int = 10) -> float:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    s.run(None, feed)
    t = time.perf_counter()
    for _ in range(reps):
        s.run(None, feed)
    return round((time.perf_counter() - t) / reps, 4)


def _quantize(src: Path, dst8: Path, dst4: Path) -> dict:
    out = {}
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(src), str(dst8), weight_type=QuantType.QInt8)
    out["int8_mb"] = _mb(dst8)
    try:
        import onnx
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

        q = MatMulNBitsQuantizer(onnx.load(str(src)), block_size=32, is_symmetric=True)
        q.process()
        q.model.save_model_to_file(str(dst4), use_external_data_format=False)
        out["int4_mb"] = _mb(dst4)
    except Exception as exc:
        out["int4_error"] = repr(exc)[:200]
    return out


def whisper_candidate(size: str) -> dict:
    from .backbones import logmel

    d = ASR / f"sherpa-onnx-whisper-{size}.en"
    fp32, int8 = d / f"{size}.en-encoder.onnx", d / f"{size}.en-encoder.int8.onnx"
    mel = logmel(np.random.randn(32000).astype(np.float32) * 0.05)[None]
    res = {"backbone": f"whisper_{size}", "fp32_mb": _mb(fp32), "int8_mb": _mb(int8) if int8.exists() else None,
           "latency_2s_fp32_1thread": _ort_latency(fp32, {"mel": mel}, 1), "latency_2s_fp32_4threads": _ort_latency(fp32, {"mel": mel}, 4)}
    if int8.exists():
        res["latency_2s_int8_1thread"] = _ort_latency(int8, {"mel": mel}, 1)
    with tempfile.TemporaryDirectory() as t:
        q4 = Path(t) / "q4.onnx"
        try:
            import onnx
            from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

            q = MatMulNBitsQuantizer(onnx.load(str(fp32)), block_size=32, is_symmetric=True)
            q.process()
            q.model.save_model_to_file(str(q4), use_external_data_format=False)
            res["int4_mb"] = _mb(q4)
            res["latency_2s_int4_1thread"] = _ort_latency(q4, {"mel": mel}, 1)
        except Exception as exc:
            res["int4_error"] = repr(exc)[:200]
    res["onnx_runtime"] = "runs (ONNX Runtime CPU)"
    res["coreml"] = "not converted: coremltools no longer converts from ONNX; needs the PyTorch Whisper module (weights host unreachable)"
    return res


class _HubertWrap:
    pass


def torch_candidate(name: str) -> dict:
    """HuBERT-Base / WavLM-Large: ONNX export (HuBERT only: disk), quantisation, Core ML conversion, torch.export."""
    import torch

    from . import backbones

    res = {"backbone": name}
    if name == "hubert":
        m = backbones._hubert()

        class Enc(torch.nn.Module):
            def __init__(self, h):
                super().__init__()
                self.h = h

            def forward(self, x):
                h = self.h.feature_extractor(x[:, None])
                h = self.h.feature_projection(h.transpose(1, 2))
                h = h + self.h.positional_embedding(h)
                h = self.h.norm(h)
                for layer in self.h.encoder.layers:
                    h = layer(h)
                return h
    else:
        from ..features.ssl import load_wavlm

        w = load_wavlm()

        class Enc(torch.nn.Module):
            def __init__(self, h):
                super().__init__()
                self.h = h

            def forward(self, x):
                return self.h.extract_features(x, output_layer=12)[0]
        m = w
    enc = Enc(m).eval()
    res["parameters_m"] = round(sum(p.numel() for p in enc.parameters()) / 1e6, 1)
    res["fp32_mb_estimate"] = round(res["parameters_m"] * 4, 1)
    res["int8_mb_estimate"] = round(res["parameters_m"] * 1.05, 1)
    res["int4_mb_estimate"] = round(res["parameters_m"] * 0.55, 1)
    x = torch.randn(1, 32000) * 0.05
    torch.set_num_threads(1)
    with torch.inference_mode():
        enc(x)
        t = time.perf_counter()
        for _ in range(5):
            enc(x)
        res["latency_2s_torch_fp32_1thread"] = round((time.perf_counter() - t) / 5, 4)
    torch.set_num_threads(4)
    with torch.inference_mode():
        t = time.perf_counter()
        for _ in range(5):
            enc(x)
        res["latency_2s_torch_fp32_4threads"] = round((time.perf_counter() - t) / 5, 4)
    try:
        torch.export.export(enc, (x,))
        res["torch_export"] = "ok (ExecuTorch entry point)"
    except Exception as exc:
        res["torch_export"] = f"failed: {repr(exc)[:160]}"
    if name == "hubert":
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "h.onnx"
            try:
                torch.onnx.export(enc, (x,), str(p), input_names=["wav"], output_names=["h"], dynamic_axes={"wav": {1: "n"}}, opset_version=17, dynamo=False)
                res["fp32_mb"] = _mb(p)
                res.update(_quantize(p, Path(t) / "h8.onnx", Path(t) / "h4.onnx"))
                feed = {"wav": x.numpy()}
                res["latency_2s_onnx_fp32_1thread"] = _ort_latency(p, feed, 1)
                res["latency_2s_onnx_int8_1thread"] = _ort_latency(Path(t) / "h8.onnx", feed, 1)
                if (Path(t) / "h4.onnx").exists():
                    res["latency_2s_onnx_int4_1thread"] = _ort_latency(Path(t) / "h4.onnx", feed, 1)
            except Exception as exc:
                res["onnx_error"] = repr(exc)[:200]
    try:
        import coremltools as ct

        traced = torch.jit.trace(enc, x)
        ml = ct.convert(traced, inputs=[ct.TensorType(name="wav", shape=(1, 32000))], convert_to="mlprogram",
                        compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.iOS16)
        with tempfile.TemporaryDirectory() as t:
            ml.save(str(Path(t) / "m.mlpackage"))
            size = sum(f.stat().st_size for f in (Path(t) / "m.mlpackage").rglob("*") if f.is_file())
        res["coreml"] = f"converted (mlprogram fp16, {round(size / 1e6, 1)} MB); not executed (no Apple hardware)"
    except Exception as exc:
        res["coreml"] = f"conversion failed: {repr(exc)[:200]}"
    return res


def _isolated(fn_name: str, arg: str) -> dict:
    code = (f"import json,resource;from kinvox_ml.p6.mobile import {fn_name} as f;r=f({arg!r});"
            "r['peak_rss_mb']=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1);print('JSON'+json.dumps(r))")
    out = subprocess.run([sys.executable, "-c", code], cwd=BACKEND, capture_output=True, text=True, timeout=3600)
    line = [l for l in out.stdout.splitlines() if l.startswith("JSON")]
    return json.loads(line[-1][4:]) if line else {"error": out.stderr[-500:]}


MB1_INT8_MB = 150.0          # frozen bar row MB1
MB1_LATENCY_1THREAD_S = 0.5  # per 2 s window, one thread of this machine


def mb1(backbone: str) -> dict:
    """MB1 eligibility for the DEPLOYMENT champion track, from docs/eval/phase6/mobile.json.
    Thresholds are the frozen bar's; this only reads measurements, it never relaxes them."""
    p = DOCS / "mobile.json"
    if not p.exists():
        return {"mobile_feasible": False, "reason": "mobile.json not built (run: python -m kinvox_ml.p6.mobile all)"}
    d = json.load(open(p))
    key = {"whisper": "whisper_base", "hubert": "hubert", "wavlm": "wavlm"}.get(backbone, backbone)
    c = d.get(key) or {}
    size = c.get("int8_mb") if c.get("int8_mb") is not None else c.get("int8_mb_estimate")
    lat = c.get("latency_2s_int8_1thread") or c.get("latency_2s_fp32_1thread") or c.get("latency_2s_torch_fp32_1thread")
    if size is None or lat is None:
        return {"mobile_feasible": False, "reason": f"no size/latency measurement for {key}", "measured": c}
    ok = size <= MB1_INT8_MB and lat <= MB1_LATENCY_1THREAD_S
    why = [] if ok else ([f"int8 {size:.0f} MB > {MB1_INT8_MB:.0f} MB"] if size > MB1_INT8_MB else []) + \
                        ([f"{lat:.2f} s/window on 1 thread > {MB1_LATENCY_1THREAD_S} s"] if lat > MB1_LATENCY_1THREAD_S else [])
    return {"mobile_feasible": bool(ok), "backbone": backbone, "int8_mb": size, "latency_2s_1thread_s": lat,
            "reason": "meets MB1" if ok else "; ".join(why), "source": "docs/eval/phase6/mobile.json",
            "thresholds": {"int8_mb": MB1_INT8_MB, "latency_2s_1thread_s": MB1_LATENCY_1THREAD_S}}


def all_candidates() -> Path:
    DOCS.mkdir(parents=True, exist_ok=True)
    res = {"note": "x86 CPU proxy (this container), not a phone; Core ML converted but not executed",
           "cpu": next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "")}
    res["whisper_tiny"] = _isolated("whisper_candidate", "tiny")
    res["whisper_base"] = _isolated("whisper_candidate", "base")
    res["hubert"] = _isolated("torch_candidate", "hubert")
    res["wavlm"] = _isolated("torch_candidate", "wavlm")
    out = DOCS / "mobile.json"
    out.write_text(json.dumps(res, indent=1))
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["all"]:
        print(all_candidates())
    elif sys.argv[1] == "mb1":
        print(json.dumps({b: mb1(b) for b in ("whisper", "hubert", "wavlm")}, indent=1))
