"""Tune ONNX Runtime CUDA execution on a verified decoder graph."""
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
import torch

import adapter
from engines import compare, measure
from reload_build import validated


def trial(folder, args, refs, options):
    stream = torch.cuda.current_stream()
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options.update(user_compute_stream=str(stream.cuda_stream), cudnn_conv_use_max_workspace="1")
    session = ort.InferenceSession(str(folder/"model.onnx"), sess_options=opts,
                                   providers=[("CUDAExecutionProvider", options)])
    session.disable_fallback()
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("missing CUDA provider")
    active = session.get_provider_options()["CUDAExecutionProvider"]
    for name in ("enable_cuda_graph", "use_tf32", "prefer_nhwc", "cudnn_conv_algo_search"):
        if active.get(name) != options[name]:
            raise ValueError(f"unconfirmed option {name}")
    x = torch.empty_like(args[0][0], memory_format=torch.contiguous_format)
    y = torch.empty_like(refs[0], memory_format=torch.contiguous_format)
    binding = session.io_binding()
    binding.bind_input("x0", "cuda", 0, np.float32, tuple(x.shape), x.data_ptr())
    binding.bind_output("result", "cuda", 0, np.float32, tuple(y.shape), y.data_ptr())

    def invoke(data):
        x.copy_(data)
        session.run_with_iobinding(binding)
        return y

    invoke(*args[0])
    scores = []
    for idx in (0, 1, 0):
        output = invoke(*args[idx])
        scores.append(compare(torch, output, refs[idx]))
    worst = max(s["relative_l2_max"] for s in scores)
    cosine = min(s["cosine_min"] for s in scores)
    if worst > .02 or cosine < .999:
        return ["drift", worst, cosine]
    return ["pass", round(measure(torch, invoke, args[0], 31)["cuda_median_ms"], 4), round(worst, 7)]


@torch.no_grad()
def tune(folder, weights):
    report, profile = validated(folder, adapter)
    if ort.__version__ != report["provenance"]["ort"]:
        raise ValueError("ORT version mismatch")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(701)
    native, samples = adapter.load(weights, profile)
    native.eval().cuda()
    refs = [native(*a).float().clone() for a in samples]
    results = []
    for algo, graph, tf32, nhwc in itertools.product(("HEURISTIC", "EXHAUSTIVE"), "01", "01", "01"):
        options = dict(cudnn_conv_algo_search=algo, enable_cuda_graph=graph,
                       use_tf32=tf32, prefer_nhwc=nhwc)
        try:
            result = trial(folder, samples, refs, options)
        except Exception as exc:
            result = ["error", type(exc).__name__]
        row = [algo, graph, tf32, nhwc, *result]
        results.append(row)
        print(json.dumps(row), flush=True)
        torch.cuda.empty_cache()
    if not any(row[4] == "pass" for row in results):
        raise RuntimeError("no valid ONNX configuration")


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        tune(Path(sys.argv[1]), Path(sys.argv[2]))
