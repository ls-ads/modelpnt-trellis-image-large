"""Compare compiled decode with native PyTorch and its CUDA graph on denoised inputs."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F
from safetensors.torch import load_file

import adapter
from engines import compare, measure, onnx_runner, explicit_stream
from reload_build import validated, tensorrt


def replay(fn, example):
    x = example.clone()
    for _ in range(4):
        fn(x)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        y = fn(x)

    def invoke(data):
        x.copy_(data)
        graph.replay()
        return y
    return invoke


def cells(x):
    return F.max_pool3d(x, 2, 2) > 0


@torch.no_grad()
def evaluate(folder, weights, latents):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report, profile = validated(folder, adapter)
    batch = profile.batch
    native, _ = adapter.load(weights, profile)
    native.eval().cuda()
    xs = load_file(str(latents))["latents"].cuda()
    if len(xs) != 32 or len(xs) % batch:
        raise ValueError("expected 32 probes")
    # A single-item run defines the reference, even at higher batch sizes.
    single = torch.cat([native(x).float() for x in xs.split(1)])
    pooled = cells(single)
    if not pooled.flatten(1).any(1).all():
        raise ValueError("empty reference structure")
    first = xs[:batch]
    reference = single[:batch]
    trt = tensorrt(torch, folder/"model.engine", reference, report["provenance"]["trt"])
    with TemporaryDirectory() as tmp:
        graph = Path(tmp)/"model.onnx"
        shutil.copyfile(folder/"model.onnx", graph)
        ort = onnx_runner(torch, graph, reference, {}, tuned=True)
        modes = {"native": native, "native_graph": replay(native, first), "ort": ort, "trt": trt,
                 "trt_graph": replay(trt, first)}
        for name, runner in modes.items():
            def assess():
                return torch.cat([runner(x).float().clone() for x in xs.split(batch)])
            y = assess()
            stats = compare(torch, y, single)
            delta = (cells(y) != pooled).flatten(1).sum(1)
            times = measure(torch, runner, (first,), 31)
            equal = torch.equal(y, assess())
            print(json.dumps(dict(batch=batch, runtime=name, stable=equal,
                                  ms=round(times["cuda_median_ms"], 4),
                                  rate=round(times["items_per_second"], 2),
                                  l2=round(stats["relative_l2_max"], 7),
                                  changed=int((delta>0).sum()), max_flips=int(delta.max()))), flush=True)
            if not equal or stats["relative_l2_max"]>.02:
                raise ValueError("instability or drift")


def main(weights, latents, out, batches=(1, 2, 4, 8, 16)):
    out.mkdir(exist_ok=False)
    errors = []
    for batch in batches:
        target = out/str(batch)
        with (out/f"{batch}.log").open("w") as log:
            rc = subprocess.call([sys.executable, "-B", "build.py", "--weights", weights, "--out", target,
                                  "--batch", str(batch), "--level", "3"], stdout=log, stderr=log)
            if not rc:
                report, = target.glob("*/report.json")
                rc = subprocess.call([sys.executable,"-B", "replay.py", weights, latents, report.parent,
                                      "measure"], stderr=log)
        if rc:
            errors.append(batch)
            print(json.dumps(dict(batch=batch, error=rc)), flush=True)
    if errors:
        raise RuntimeError("one or more batch checks failed")


if __name__ == "__main__":
    weights, latents, folder = map(Path, sys.argv[1:4])
    if len(sys.argv) == 5 and sys.argv[4] == 'measure':
        with explicit_stream(torch):
            evaluate(folder, weights, latents)
    else:
        sizes = tuple(int(v) for v in sys.argv[4:]) or (1, 2, 4, 8, 16)
        if not set(sizes).issubset({1, 2, 4, 8, 16, 32}) or len(set(sizes)) != len(sizes):
            raise ValueError("choose distinct supported batch sizes")
        main(weights, latents, folder, sizes)
