# modelpnt-trellis-image-large

Compiles the dense sparse-structure decoder used by TRELLIS.2. Its
[checkpoint](https://huggingface.co/microsoft/TRELLIS-image-large)
and four Microsoft source files are pinned by revision and verified by
SHA-256. The adapter excludes unused sparse layer registrations. The input
is a float32 tensor of shape [B,8,16,16,16]. The output is occupancy logits.

## Geometry qualification

**Use single-item native PyTorch for geometry-sensitive work.** Numerical
agreement on dense logits alone does not preserve topology. In the
[32-example replay](results/replay.json), even native batches of two changed
one pooled mask. ORT changed nine and TensorRT at batch one changed eight.
The [downstream test](https://github.com/ls-ads/modelpnt-trellis2/blob/codex/colab-compiler/compiler/results/geometry.json)
shows how one to three changed cells can alter the eventual mesh. No automatic
replacement is enabled. The occupancy and replay checks report differences
for inspection. A zero exit alone does not qualify equivalence.

Run `python replay.py /tmp/checkpoint /tmp/latents.safetensors /tmp/replay`
for batches 1 through 16 in powers of two across five execution modes.
Run `python replay.py /tmp/checkpoint /tmp/latents.safetensors /tmp/replay32 32`
for batch 32. TensorRT graph replay reached 192.89 decoder inputs per second
at batch 16 and 192.79 at batch 32. Both changed 13 of 32 masks. These rates
exclude denoising and mesh extraction. To export the native,
ONNX and TensorRT 32-cubed masks on the same input examples, run
`python grid_inputs.py BUILD /tmp/checkpoint /tmp/latents.safetensors /tmp/pooled.safetensors`.
Keep the trusted local BUILD directory and the private latents on one host.

## A100-SXM4-40GB results

Use an explicit, non-null CUDA stream for ONNX Runtime. Earlier builds on
the default stream passed two probes but produced stale results on a
longer sequence. Disregard the old ORT numbers in the historical files.
The current compiler enforces stream ordering at the build boundary.

The [occupancy run](results/occupancy.json) used 32 nonempty examples
from the native 12-step structure flow with zero context. Worst intersection
over union was 0.996716 for tuned ORT and 0.998924 for TensorRT. This
compares occupied cells before meshing. Neither path is bit-exact. The
fastest tuned ORT configuration measured 8.20 ms over 31 repetitions.
The separate engine reload measured 6.04 ms for TensorRT and 13.53 ms
for PyTorch. See the report for the conservative ORT reload timing.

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
per runner. To regenerate the test inputs use latents.py from the
[TRELLIS.2 compiler](https://github.com/ls-ads/modelpnt-trellis2/tree/codex/colab-compiler/compiler).
Run occupancy.py and qualify_ort.py with the build directory, decoder
checkpoint directory and latent safetensors file as positional arguments.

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

## Photo-conditioned probes

Run `python photo_masks.py /tmp/checkpoint /tmp/scratch` after generating
`photo-latents.safetensors` with the TRELLIS.2 photographs.py guided phase.
This applies the single-item native decoder to every latent, retaining
the original upstream backend label. The printed change count is the
symmetric difference of the two sets of occupied cells. The resulting
`photo-masks.safetensors` feeds the paired mesh comparison.

For the separate denoising benchmark, append `native` to the command.
This explicitly requires a file containing only the native latents and
writes the native grid used by all downstream transformer variants. Keep
these files in a separate scratch directory from the three-way test.

## Compare structure schedules

After the native photo baseline and the TRELLIS.2 structureflow action,
run the modelpnt structuregrids action or its equivalent in the compiler
directory with the same trusted scratch data.

```sh
python structure_compare.py /tmp/decoder-weights /content/modelpnt-compile/reference
```

Use the pinned decoder snapshot as the first argument. The native decoder
processes one image at a time for all nine schedules. The serial PyTorch
grid must match the recorded reference exactly. Each row reports the two
site counts, symmetric differences and intersection over union in dog,
pottery order. Keep structure-grids.safetensors for structuremeshes.

For the final-step comparison, use modelpnt tailgrids or append `tail`
to the structure_compare.py command. This reads tail-routes.safetensors
and writes tail-grids.safetensors. The expected inputs are serial and
CUDA graph PyTorch, plus ONNX Runtime and TensorRT on the last 1, 2, 4,
8 or 12 steps. Both native grids must match the original serial reference.

On the A100-SXM4 40 GB, both native references reproduced 1120 dog
and 3180 pottery sites. All 12 schedules preserved dog occupancy. The
last 1, 2, 4, 8 and 12 compiled steps changed 2, 3, 15, 107 and 51
pottery sites with ONNX Runtime and 1, 6, 47, 186 and 309 with TensorRT.
A shorter compiled interval does not guarantee smaller differences.
