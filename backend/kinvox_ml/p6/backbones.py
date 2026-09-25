"""Frozen representation backbones for the Phase 6 countermeasure challengers.

Each returns per-layer [mean, std] pooling over time, shape (L, 2*D), float16:
    wavlm    WavLM-Large, 13 x 2048   (316 M params; MIT)
    hubert   HuBERT-Base encoder from the soft-unit checkpoint (bshall/hubert, fine-tuned for soft units),
             13 x 1536 (95 M; MIT)
    whisper  Whisper base.en encoder (sherpa-onnx ONNX export, block outputs exposed), 7 x 1024 (~20 M; MIT)
    whisper_tiny  Whisper tiny.en encoder, 5 x 768 (~8 M; MIT)

    python -m kinvox_ml.p6.backbones <bank> <backbone>   -> p6_cache/bank_<bank>/feat_<backbone>.npy (resumable)
"""

from __future__ import annotations

import functools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from ..registry import BACKEND

ASR = BACKEND / "models" / "asr"
HUBERT_CKPT = Path(os.environ.get("KINVOX_P5_MODELS", "/home/user/p5models")) / "hubert-soft-35d9f29f.pt"
DIMS = {"wavlm": (13, 2048), "hubert": (13, 1536), "whisper": (7, 1024), "whisper_tiny": (5, 768)}


def _pool(hs: list[np.ndarray]) -> np.ndarray:
    return np.stack([np.concatenate([h.mean(0), h.std(0)]) for h in hs]).astype(np.float16)


@functools.lru_cache(maxsize=1)
def _hubert():
    import torch

    from ..third_party.hubert.model import Hubert

    m = Hubert(mask=False)
    sd = torch.load(HUBERT_CKPT, map_location="cpu", weights_only=False)["hubert"]
    m.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False)
    return m.eval()


def hubert(wav: np.ndarray) -> np.ndarray:
    import torch

    m = _hubert()
    x = torch.from_numpy(np.asarray(wav, np.float32))[None, None]
    with torch.inference_mode():
        h = m.feature_extractor(x)
        h = m.feature_projection(h.transpose(1, 2))
        h = h + m.positional_embedding(h)
        h = m.norm(h)
        hs = [h[0].numpy()]
        for layer in m.encoder.layers:
            h = layer(h)
            hs.append(h[0].numpy())
    return _pool(hs)


@functools.lru_cache(maxsize=2)
def _whisper(size: str):
    import onnx
    import onnxruntime as ort

    p = ASR / f"sherpa-onnx-whisper-{size}.en" / f"{size}.en-encoder.onnx"
    m = onnx.load(p)
    names = ["/audioEncoder/Add_output_0"] + [n.output[0] for n in m.graph.node
                                              if n.output and n.output[0].endswith("/Add_1_output_0") and "/blocks." in n.output[0] and n.output[0].count("/") == 3]
    for n in names:
        m.graph.output.append(onnx.helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, None))
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(os.environ.get("KINVOX_FEAT_THREADS", "2"))
    return ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"]), names


@functools.lru_cache(maxsize=1)
def _melfb():
    import librosa

    return librosa.filters.mel(sr=16000, n_fft=400, n_mels=80, htk=False, norm="slaney").astype(np.float32)


def logmel(x: np.ndarray) -> np.ndarray:
    import librosa

    s = np.abs(librosa.stft(np.asarray(x, np.float32), n_fft=400, hop_length=160, window="hann", center=True)) ** 2
    lm = np.log10(np.maximum(_melfb() @ s[:, :-1], 1e-10))
    lm = np.maximum(lm, lm.max() - 8.0)
    return ((lm + 4.0) / 4.0).astype(np.float32)


def whisper(wav: np.ndarray, size: str = "base") -> np.ndarray:
    sess, names = _whisper(size)
    outs = sess.run(names, {"mel": logmel(wav)[None]})
    d = outs[-1].shape[-1]
    return _pool([o[0] if o[0].shape[-1] == d else o[0].T for o in outs])


def wavlm(wav: np.ndarray) -> np.ndarray:
    from ..features.ssl import pooled_layers

    return pooled_layers(wav)


EXTRACT = {"wavlm": wavlm, "hubert": hubert, "whisper": whisper, "whisper_tiny": lambda w: whisper(w, "tiny")}


def extract_bank(name: str, backbone: str) -> Path:
    import torch

    from .bank6 import Bank6

    torch.set_num_threads(int(os.environ.get("KINVOX_FEAT_THREADS", "2")))
    b = Bank6(name)
    L, D = DIMS[backbone]
    part, done_p = b.dir / f"feat_{backbone}.partial.npy", b.dir / f"feat_{backbone}.done"
    arr = np.lib.format.open_memmap(part, mode="r+" if part.exists() else "w+", dtype=np.float16, shape=(len(b), L, D))
    start = int(done_p.read_text()) if done_p.exists() else 0
    fn = EXTRACT[backbone]
    t0 = time.time()
    for i in range(start, len(b)):
        arr[i] = fn(b.wav(i))
        if (i + 1) % 200 == 0 or i + 1 == len(b):
            arr.flush()
            done_p.write_text(str(i + 1))
            print(f"  {backbone} {name}: {i + 1}/{len(b)} ({(time.time() - t0) / (i + 1 - start):.3f}s/window)", flush=True)
    arr.flush()
    del arr
    out = b.dir / f"feat_{backbone}.npy"
    part.rename(out)
    done_p.unlink(missing_ok=True)
    (b.dir / f"feat_{backbone}.json").write_text(json.dumps({"backbone": backbone, "shape": [len(b), L, D], "seconds": round(time.time() - t0, 1)}))
    return out


if __name__ == "__main__":
    print(extract_bank(sys.argv[1], sys.argv[2]))
