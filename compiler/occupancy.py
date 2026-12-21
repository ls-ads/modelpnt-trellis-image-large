"""Check the downstream occupancy decision on held-out decoder latents."""
from pathlib import Path
import json
import sys
import tempfile

import torch

import adapter
from engines import explicit_stream, compare, onnx_runner
from reload_build import tensorrt, validated


@torch.no_grad()
def occupancy(folder, weights, latents=None, count=32):
    import shutil
    import onnxruntime as ort
    report, profile = validated(folder, adapter)
    if profile.batch != 1 or report["provenance"]["ort"] != ort.__version__:
        raise ValueError("requires a matching single-item build")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    native, samples = adapter.load(weights, profile)
    native.eval().cuda()
    reference = native(*samples[0]).float()
    trt = tensorrt(torch, folder/"model.engine", reference, report["provenance"]["trt"])
    with tempfile.TemporaryDirectory() as tmp:
        graph = Path(tmp)/"model.onnx"
        shutil.copyfile(folder/"model.onnx", graph)
        runner = onnx_runner(torch, graph, reference, {}, tuned=True)
        if latents is not None:
            from safetensors.torch import load_file
            data = load_file(str(latents))["latents"].cuda()
            if data.shape != (count, 8, 16, 16, 16):
                raise ValueError("unexpected probes")
        torch.manual_seed(85701)
        stats = {k: [] for k in ("onnx", "trt")}
        for i in range(count):
            x = torch.randn_like(samples[0][0]) if latents is None else data[i:i+1]
            expected = native(x).float()
            for key, fn in (("onnx", runner), ("trt", trt)):
                actual = fn(x)
                scores = compare(torch, actual, expected)
                a, b = actual > 0, expected > 0
                union = (a | b).sum().item()
                flips = (a ^ b).sum().item()
                stats[key].append(dict(sample=i, flips=flips, occupied=b.sum().item(),
                                       iou=1-flips/max(union, 1), **scores))
        for key, rows in stats.items():
            print(json.dumps(dict(backend=key, probes=count,
                                  input="noise" if latents is None else "denoised",
                                  worst_id=max(rows, key=lambda r:r["relative_l2_max"])["sample"],
                                  first_l2=rows[0]["relative_l2_max"],
                                  min_occupied=min(r["occupied"] for r in rows),
                                  empty=sum(r["occupied"] == 0 for r in rows),
                                  max_flips=max(r["flips"] for r in rows),
                                  changed=sum(r["flips"] > 0 for r in rows),
                                  min_iou=min(r["iou"] for r in rows),
                                  max_l2=max(r["relative_l2_max"] for r in rows))), flush=True)
        return stats


if __name__ == "__main__":
    with explicit_stream(torch):
        occupancy(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv)>3 else None)
