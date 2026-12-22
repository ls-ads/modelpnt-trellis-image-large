"""Use only the native, single-item decoder on matched photo latents."""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from profiles import Profile
import adapter


@torch.no_grad()
def main(weights, root, native_only=False):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, _ = adapter.load(weights, Profile())
    model.eval().cuda()
    xs = load_file(str(root/"photo-latents.safetensors"))
    grids = {}
    tags = ("native",) if native_only else ("native", "onnx", "trt")
    if set(xs) != set(tags):
        raise ValueError("missing backend")
    for tag in tags:
        if xs[tag].shape != (2,8,16,16,16):
            raise ValueError("expected two structure latents")
        logits = torch.cat([model(x.cuda()).float() for x in xs[tag].split(1)])
        if not torch.isfinite(logits).all():
            raise ValueError("invalid logits")
        grid = torch.nn.functional.max_pool3d(logits, 2, 2)[:,0] > 0
        grids[tag] = grid.cpu().contiguous()
        print(json.dumps(dict(backend=tag, sites=grid.flatten(1).sum(1).tolist(),
                              changes=(grids[tag]!=grids["native"]).flatten(1).sum(1).tolist())), flush=True)
    save_file(grids, str(root/"photo-masks.safetensors"))


if __name__ == "__main__":
    if sys.argv[3:] not in ([], ["native"]):
        raise ValueError("expected optional native mode")
    main(Path(sys.argv[1]), Path(sys.argv[2]), bool(sys.argv[3:]))
