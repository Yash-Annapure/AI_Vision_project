"""ONNX / INT8 benchmark on the laptop CPU (README.md: rule and prediction written before the run). The two models the
app runs during labelling: SAM 2.1 tiny's image encoder (once per window it reads) and DINOv2 ViT-S/14 (once per label
suggestion). Each is exported to ONNX (float32) and quantized to INT8 (ONNX Runtime dynamic quantization of its
weights), timed against PyTorch on the same inputs with the same number of threads, and its outputs compared with
PyTorch's: SAM's outline from a click, DINOv2's features of an outlined area, and layer 3's suggestions on a replay.
  python bench.py    # self-test, no model or data needed
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "layer3-choice"))
import choice3  # noqa: E402  queue replay (brings look3, look2, run)

look3, look2, run = choice3.look3, choice3.look2, choice3.run
THREADS = 8  # the laptop's cores; PyTorch and ONNX Runtime both get exactly this many
SPEEDUP, SAM_IOU, DINO_COS, SAME_SUGGESTION = 1.5, 0.98, 0.99, 0.99  # decision rule (README)
OUT = run.ROOT / "data" / "onnx"  # exported models (gitignored)


class SamEncoder(torch.nn.Module):
    """SAM 2's image reading exactly as SAM2ImagePredictor.set_image computes it, as one module to export."""

    def __init__(self, model, sizes):
        super().__init__()
        self.model, self.sizes = model, sizes

    def forward(self, x):
        _, feats, _, _ = self.model._prepare_backbone_features(self.model.forward_image(x))
        if self.model.directly_add_no_mem_embed:
            feats[-1] = feats[-1] + self.model.no_mem_embed
        out = [f.permute(1, 2, 0).reshape(1, -1, *s) for f, s in zip(feats[::-1], self.sizes[::-1])][::-1]
        return out[-1], out[0], out[1]  # image_embed, high-res features (2 levels)


class DinoTokens(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net.forward_features(x)


def sam_input(pred, rgb):
    return pred._transforms(rgb)[None]  # resize to 1024 and normalise, as set_image does


def dino_input(ext, rgb):
    """Extractor's own preprocessing (resize to 448, normalise)."""
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].float() / 255
    x = F.interpolate(x, (ext.size, ext.size), mode="bilinear", antialias=True, align_corners=False)
    return (x - ext.mean) / ext.std


def dino_grid(ext, tokens):
    """Extractor's own post-processing: patch tokens, unit length, on the 32 x 32 grid."""
    if isinstance(tokens, (list, tuple)):  # ONNX Runtime returns a list of outputs, PyTorch a tensor
        tokens = tokens[0]
    t = torch.as_tensor(tokens)[0, ext.net.num_prefix_tokens:]
    g = ext.size // 14
    return F.normalize(t, dim=-1).view(g, g, -1)


def export(models):
    """ONNX (float32) and INT8 files for both models; skipped when they already exist."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    OUT.mkdir(parents=True, exist_ok=True)
    pred, ext = models
    for name, net, x in (("sam", SamEncoder(pred.model, pred._bb_feat_sizes), torch.zeros(1, 3, 1024, 1024)),
                         ("dino", DinoTokens(ext.net), torch.zeros(1, 3, ext.size, ext.size))):
        f32, i8 = OUT / f"{name}.onnx", OUT / f"{name}_int8.onnx"
        if not f32.exists():
            with torch.inference_mode():
                torch.onnx.export(net.eval(), (x,), str(f32), opset_version=17, dynamo=False, input_names=["x"])
        if not i8.exists():
            quantize_dynamic(str(f32), str(i8), weight_type=QuantType.QInt8)
    return {k: OUT / f"{k}.onnx" for k in ("sam", "sam_int8", "dino", "dino_int8")}


def session(path):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads, o.inter_op_num_threads = THREADS, 1
    s = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
    return lambda x: s.run(None, {"x": x.numpy()})


def timed(fn, xs, warm=2):
    """Median seconds per input after warm-up runs."""
    for x in xs[:warm]:
        fn(x)
    secs = []
    for x in xs:
        t0 = time.perf_counter()
        fn(x)
        secs.append(time.perf_counter() - t0)
    return float(np.median(secs))


def sam_mask(pred, feats, hw, click):
    """The app's first click on given features: SAM's 3 masks, the smallest kept."""
    pred._features = {"image_embed": torch.as_tensor(feats[0]), "high_res_feats": [torch.as_tensor(f) for f in feats[1:]]}
    pred._orig_hw, pred._is_image_set, pred._is_batch = [hw], True, False
    masks, scores, _ = run.predict(pred, [click], [1])
    return masks[run.pick(masks, scores, "smallest")]


def decide(rows):
    """rows: per model and variant: speed-up and whether its outputs match. Adopt if both hold (rule, README)."""
    out = []
    for r in rows:
        ok = r["speedup"] >= SPEEDUP and r["match"]
        out.append(f"- {r['model']} {r['variant']}: {r['speedup']:.2f}x faster (bar {SPEEDUP}x), outputs "
                   f"{'match' if r['match'] else 'do not match'} ({r['check']}) -> **{'adopt' if ok else 'keep PyTorch'}**")
    return out


def selftest():
    assert timed(lambda x: sum(range(1000)), [0] * 5) >= 0
    rows = [dict(model="sam", variant="onnx", speedup=1.6, match=True, check="iou 0.99"),
            dict(model="sam", variant="int8", speedup=2.0, match=False, check="iou 0.90"),
            dict(model="dino", variant="onnx", speedup=1.2, match=True, check="cos 1.00")]
    d = decide(rows)
    assert "adopt" in d[0] and "keep PyTorch" in d[1] and "keep PyTorch" in d[2]

    class E:  # stands in for the Extractor: 1 prefix token, a 2 x 2 grid of 3 numbers (size 28 / 14 = 2)
        size, net = 28, type("N", (), {"num_prefix_tokens": 1})()

    tok = np.random.default_rng(0).normal(size=(1, 5, 3)).astype(np.float32)
    assert torch.allclose(dino_grid(E, [tok]), dino_grid(E, torch.from_numpy(tok)))  # list (ONNX) = tensor (PyTorch)
    print("selftest ok")


if __name__ == "__main__":
    selftest()
