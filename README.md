# modelpnt-trellis-image-large

Compiles the dense sparse-structure decoder used by TRELLIS.2. Its
[checkpoint](https://huggingface.co/microsoft/TRELLIS-image-large)
and four Microsoft source files are pinned by revision and verified by
SHA-256. The adapter excludes unused sparse layer registrations. The input
is a float32 tensor of shape [B,8,16,16,16]. The output is occupancy logits.

On a Colab A100-SXM4-40GB, batch 1 FP16, median of 15 measurements,
PyTorch took 13.47 ms, ONNX Runtime 35.11 ms and TensorRT 7.39 ms.
See [the measured results](results/a100-fp16-b1.json).

The compiler contains no weights or generated engines. Review the upstream
terms and adapter before running. Keep inputs and generated artifacts private.

## Rebuild

Use Linux x86-64, Python 3.12.11 and an NVIDIA driver compatible with CUDA
12.4. Install in a fresh virtual environment. Direct dependencies are pinned,
transitive dependencies can vary.

```sh
uv pip install --index-strategy unsafe-best-match --index https://download.pytorch.org/whl/cu124 --index https://pypi.nvidia.com -r compiler/requirements.txt
cd compiler
python -B -m unittest discover
python -c "from pathlib import Path; import adapter; adapter.fetch(Path('/tmp/checkpoint'))"
python build.py --weights /tmp/checkpoint --out /tmp/private-build --precision fp16 --batch 1 --level 5
```

The default device is A100 SM80. To target another device, rebuild there
with the GPU name token and compute capability (e.g. --gpu L4 --sm 89).
Select --precision fp32, fp16 or bf16 and --batch 1, 2, 4, 8, 16 or 32
subject to available memory. --workspace-mib controls TensorRT workspace.
Unvalidated combinations are experiments. Do not reuse plans on other devices.

Both runtimes must pass two synthetic examples, minimum item cosine 0.999 and
maximum relative L2 0.02. The report contains compiler versions, input profile,
source and artifact hashes, build time, and median CUDA time after three
warmups. These checks do not certify mesh quality or throughput of the pipeline.
A failed report must never be deployed.
