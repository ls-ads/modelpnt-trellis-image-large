"""Reopen only locally built and verified A100 artifacts in an isolated process."""
import json
from pathlib import Path
import subprocess

from profiles import Profile, digest, verify_file
from engines import explicit_stream, compare, measure


def validated(folder, adapter):
    import torch
    report = json.loads((folder/"report.json").read_bytes())
    profile = Profile(**report["profile"])
    facts = report["provenance"]
    if (report["state"] != "pass" or profile.identity(facts) != folder.name
            or (facts["model"], facts["revision"]) != (adapter.MODEL, adapter.REVISION)):
        raise ValueError("unverified build")
    device = torch.cuda.get_device_properties(0)
    profile.verify(device.name, device.major, device.minor)
    driver = subprocess.check_output(["nvidia-smi", "--id=0", "--query-gpu=driver_version",
                                      "--format=csv,noheader"], text=True).strip()
    if (device.name, driver, torch.__version__, torch.version.cuda) != (
            facts["gpu"], facts["driver"], facts["torch"], facts["cuda"]):
        raise ValueError("runtime changed")
    for name in ("adapter.py", "profiles.py", "engines.py", "build.py"):
        verify_file(Path(__file__).with_name(name), facts["sources"][name])
    for name, expected in report["files"].items():
        if Path(name).name != name or (folder/name).is_symlink():
            raise ValueError("unexpected build path")
        verify_file(folder/name, expected)
    if not {"model.engine", "optimized.onnx"}.issubset(report["files"]):
        raise ValueError("missing compiled artifact")
    return report, profile


def tensorrt(torch, path, ref, version):
    import tensorrt as trt
    if version != trt.__version__:
        raise ValueError("TensorRT version mismatch")
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(path.read_bytes())
    if engine is None:
        raise ValueError("deserialization failed")
    context = engine.create_execution_context()
    if (not context or tuple(engine.get_tensor_shape("result")) != tuple(ref.shape)
            or engine.get_tensor_dtype("result") != trt.float32):
        raise ValueError("invalid output")

    def run(*inputs):
        if not runtime or not logger or len(inputs)+1 != engine.num_io_tensors:
            raise ValueError("unexpected input count")
        for i, x in enumerate(inputs):
            name = f"x{i}"
            dtype = {torch.float32: trt.float32, torch.int32: trt.int32, torch.int64: trt.int64}[x.dtype]
            if (x.device != ref.device or not x.is_contiguous()
                    or tuple(engine.get_tensor_shape(name)) != tuple(x.shape)
                    or engine.get_tensor_dtype(name) != dtype or not context.set_tensor_address(name, x.data_ptr())):
                raise ValueError("input mismatch")
        y = torch.empty_like(ref, memory_format=torch.contiguous_format)
        if (not context.set_tensor_address("result", y.data_ptr())
                or not context.execute_async_v3(torch.cuda.current_stream().cuda_stream)):
            raise RuntimeError("execution failed")
        return y
    return run


def evaluate(folder, root):
    import adapter
    import torch
    import onnxruntime as ort
    import numpy as np
    report, profile = validated(folder, adapter)
    if ort.__version__ != report["provenance"]["ort"]:
        raise ValueError("ORT version mismatch")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(7331)
    with explicit_stream(torch), torch.no_grad():
        native, samples = adapter.load(root, profile)
        native.eval().cuda()
        refs = [native(*args).float() for args in samples]
        stream = torch.cuda.current_stream()
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        session = ort.InferenceSession(str(folder/"optimized.onnx"), sess_options=opts,
                                       providers=[("CUDAExecutionProvider", dict(
                                           user_compute_stream=str(stream.cuda_stream), use_tf32="0"))])
        session.disable_fallback()
        if session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("missing CUDA provider")

        def onnx(*args):
            out = torch.empty_like(refs[0], memory_format=torch.contiguous_format)
            binding = session.io_binding()
            for i, data in enumerate(args):
                dtype = {torch.float32: np.float32, torch.int32: np.int32, torch.int64: np.int64}[data.dtype]
                if not data.is_contiguous() or data.device != out.device:
                    raise ValueError("invalid input layout")
                binding.bind_input(f"x{i}", "cuda", 0, dtype, tuple(data.shape), data.data_ptr())
            binding.bind_output("result", "cuda", 0, np.float32, tuple(out.shape), out.data_ptr())
            session.run_with_iobinding(binding)
            return out

        trt = tensorrt(torch, folder/"model.engine", refs[0], report["provenance"]["trt"])
        times = {"native": measure(torch, native, samples[0], 31)["cuda_median_ms"]}
        results = {}
        for key, runner in (("onnx", onnx), ("trt", trt)):
            scores = [compare(torch, runner(*args), ref) for args, ref in zip(samples, refs, strict=True)]
            results[key] = scores
            if all(s["relative_l2_max"] <= .02 and s["cosine_min"] >= .999 for s in scores):
                times[key] = measure(torch, runner, samples[0], 31)["cuda_median_ms"]
        print(json.dumps(dict(batch=profile.batch, precision=profile.precision, ms=times,
                              best=min(times, key=times.get), scores=results), allow_nan=False), flush=True)
        if len(times) != 3:
            raise ValueError("holdout drift")


if __name__ == "__main__":
    import sys
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]))
