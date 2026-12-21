"""Retain pooled 512-pipeline structure masks for downstream geometry checks."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import shutil

import torch
from safetensors.torch import load_file, save_file

import adapter
from reload_build import validated, tensorrt
from engines import explicit_stream, onnx_runner


@torch.no_grad()
def export(folder, weights, latents, target):
    report, profile = validated(folder, adapter)
    if profile.batch != 1:
        raise ValueError("single-sample profiles only")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    native, _ = adapter.load(weights, profile)
    native.eval().cuda()
    xs = load_file(str(latents))["latents"].cuda()
    ref = native(xs[:1]).float()
    trt = tensorrt(torch, folder/"model.engine", ref, report["provenance"]["trt"])
    with TemporaryDirectory() as tmp:
        graph = Path(tmp)/"model.onnx"
        shutil.copyfile(folder/"model.onnx", graph)
        ort = onnx_runner(torch, graph, ref, {}, tuned=True)
        outputs = {}
        for name, fn in (("native", native), ("trt", trt), ("onnx", ort)):
            cells = []
            for x in xs.split(1):
                y = fn(x).float()
                if not torch.isfinite(y).all():
                    raise ValueError("nonfinite occupancy")
                cells.append(torch.nn.functional.max_pool3d(y, 2, 2)>0)
            outputs[name] = torch.cat(cells)[:, 0].contiguous().cpu()
            delta = (outputs[name] != outputs["native"]).flatten(1).sum(1)
            print(json.dumps(dict(backend=name, changed=int((delta>0).sum()), max_flips=int(delta.max()))),
                  flush=True)
        save_file(outputs, str(target))


if __name__ == "__main__":
    with explicit_stream(torch):
        export(*map(Path, sys.argv[1:]))
