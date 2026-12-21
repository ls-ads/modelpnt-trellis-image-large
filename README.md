# modelpnt-trellis-image-large

Compiles the dense sparse-structure decoder used by TRELLIS.2. Its
[checkpoint](https://huggingface.co/microsoft/TRELLIS-image-large)
and four Microsoft source files are pinned by revision and verified by
SHA-256. The adapter excludes unused sparse layer registrations. The input
is a float32 tensor of shape [B,8,16,16,16]. The output is occupancy logits.

## A100-SXM4-40GB results

In the original [FP16 sweep](results/a100-sweep.json) with TF32 off,
TensorRT level 5 reached 233.6 items/s at batch four and 242.2 at batch
32. The initial BF16 Conv graph was rejected. The [revised mixed BF16 experiment](results/mixed-bf16.json) uses rounded
convolution boundaries and FP32 convolutions and activations. It passed the
two numerical probes, but took 17.42 ms in ORT and 48.79 ms in TensorRT
versus 13.47 ms in PyTorch. Use FP16 for throughput comparisons.

The [ORT sweep](results/a100-ort.json) tested 16 options on seed 701.
The new default uses TF32, NHWC, heuristic search and CUDA graph replay.
Use --ort baseline to turn those options off. The first call captures
a graph and subsequent calls reuse fixed buffers. Clone a returned tensor
before the next call if you need to keep its contents. Use a single stream
per runner. Median CUDA times in ms using the integrated profile at level 3:

| Batch | PyTorch | ORT CUDA | TensorRT |
| --- | ---: | ---: | ---: |
| [1](results/a100-tuned.json) | 16.89 | 10.28 | 7.60 |
| [4](results/a100-tuned4.json) | 50.91 | 31.33 | 21.29 |

To reopen a verified build from a trusted local directory use
`python reload_build.py /path/to/build-hash /tmp/checkpoint`.
The reload check uses its own conservative ORT settings. To repeat the
batch-one ORT tuning grid, pass the same arguments to tune_ort.py.
The profile sweep runs via `python sweep.py /tmp/checkpoint /tmp/new-grid`.
The original defaults were measured before the tuning change.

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
