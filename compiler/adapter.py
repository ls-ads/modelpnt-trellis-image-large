"""Load only the pinned dense 3D decoder. No sparse extension is needed."""
import importlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from profiles import verify_file

MODEL = "microsoft/TRELLIS-image-large"
REVISION = "25e0d31ffbebe4b5a97464dd851910efc3002d96"
CODE = "75fbf0183001ed9876c8dbb35de6b68552ee08bd"
STEM = "ckpts/ss_dec_conv3d_16l8_fp16"
FILES = {
    STEM+".safetensors": "1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a",
    STEM+".json": "646781293f1cda74720de85d1cef50a957fb4aebd9a4bd014e454e32f2330ac5",
    "modules/utils.py": "09fb39eb94844417e186acf6e073fa376e49117078c3c69c887dfa85468e8418",
    "modules/norm.py": "f89c40abf3356f7b06fc85f0498cd77eefb677a0e0d370a43d14a735f4c40172",
    "modules/spatial.py": "cfab71d7106b4fdf6cbdd2885646b5590d13439f9308c5b924c069afcdbf185d",
    "models/sparse_structure_vae.py": "d32e4490b2f5356b72229ee7c8fb25702238b4f0877c49f1cae15ddc9ca615bc",
}


def fetch(root):
    from urllib.request import urlopen
    import shutil
    for name, expected in FILES.items():
        base = (f"https://huggingface.co/{MODEL}/resolve/{REVISION}/" if name.startswith("ckpts/") else
                f"https://raw.githubusercontent.com/microsoft/TRELLIS.2/{CODE}/trellis2/")
        path = root/name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with urlopen(base+name, timeout=120) as src, path.with_suffix(".partial").open("wb") as dst:
                shutil.copyfileobj(src, dst)
            verify_file(path.with_suffix(".partial"), expected).replace(path)
        verify_file(path, expected)


def load(root, profile):
    import torch
    from safetensors.torch import load_file
    for name, expected in FILES.items():
        verify_file(root/name, expected)
    with TemporaryDirectory() as tmp:
        for name in FILES:
            if not name.endswith(".py"):
                continue
            path = Path(tmp)/"decoder_source"/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.parent.joinpath("__init__.py").touch()
            source = (root/name).read_text()
            if name == "modules/utils.py":
                # Remove only sparse layer registration from the shared cast helpers.
                source = "\n".join(line for line in source.splitlines()
                                   if not line.startswith(("from ..modules import sparse", "    sp.Sparse")))
            path.write_text(source)
        (Path(tmp)/"decoder_source/__init__.py").touch()
        sys.path.insert(0, tmp)
        try:
            module = importlib.import_module("decoder_source.models.sparse_structure_vae")
            net = module.SparseStructureDecoder(**json.loads((root/(STEM+".json")).read_bytes())["args"])
        finally:
            sys.path.pop(0)
    net.load_state_dict(load_file(str(root/(STEM+".safetensors"))), strict=True)
    x = torch.randn(profile.batch, 8, 16, 16, 16, device="cuda")
    return net, [(x,), (x.flip(-1).contiguous(),)]


def convert(model, profile):
    import torch
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[profile.precision]
    # Conv in opset 18 cannot take BF16 activations. Keep BF16 storage
    # and round at convolution boundaries, exposing FP32 Conv to both parsers.
    def mixed_conv(self, x):
        bias = None if self.bias is None else self.bias.float()
        x = x.bfloat16().float()
        return self._conv_forward(x, self.weight.float(), bias).bfloat16().float()

    # ORT CUDA 1.21 also lacks BF16 QuickGelu for fused SiLU.
    model.dtype = torch.float32 if dtype == torch.bfloat16 else dtype
    for part in (model.middle_block, model.blocks):
        for layer in part.modules():
            if isinstance(layer, torch.nn.Conv3d):
                layer.to(dtype=dtype)
                if dtype == torch.bfloat16:
                    layer.forward = mixed_conv.__get__(layer)
    return model
