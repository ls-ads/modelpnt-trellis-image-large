"""Decode all structure schedules with the same batch-one native model."""
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file, save_file

import adapter
from profiles import Profile


def compare(reference, grid):
    if reference.shape != grid.shape or grid.dtype != torch.bool or reference.dtype != torch.bool:
        raise ValueError("expected matched boolean occupancy grids")
    left, right = reference.flatten(1), grid.flatten(1)
    if not (left.any(1) & right.any(1)).all():
        raise ValueError("empty grid")
    return dict(sites=right.sum(1).tolist(), changes=(left != right).sum(1).tolist(),
                iou=((left & right).sum(1)/(left | right).sum(1)).tolist())


def route_names(suite):
    if suite == "structure":
        return {engine+"_"+mode for engine in ("native", "onnx", "trt")
                for mode in ("serial", "guidance", "photos")}
    if suite == "tail":
        return {"native_serial", "native_graph"} | {
            f"{backend}_last{n}" for backend in ("onnx", "trt") for n in (1, 2, 4, 8, 12)}
    raise ValueError("unknown structure experiment")


@torch.no_grad()
def run(weights, root, suite="structure"):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    reference = load_file(str(root/"photo-masks.safetensors"))["native"]
    expected = route_names(suite)
    xs = load_file(str(root/f"{suite}-routes.safetensors"))
    if set(xs) != expected or reference.shape != (2,32,32,32):
        raise ValueError("incomplete grid comparison")
    model, _ = adapter.load(weights, Profile())
    model.eval().cuda()
    grids = {}
    for name, x in sorted(xs.items()):
        if x.shape != (2,8,16,16,16):
            raise ValueError("unexpected latent shape")
        logits = torch.cat([model(item.cuda()).float() for item in x.split(1)])
        if not torch.isfinite(logits).all():
            raise ValueError("invalid logits")
        grid = (torch.nn.functional.max_pool3d(logits,2,2)[:,0] > 0).cpu().contiguous()
        if name in ("native_serial", "native_graph") and not torch.equal(grid, reference):
            raise ValueError("native reference changed")
        grids[name] = grid
        print(json.dumps(dict(route=name, **compare(reference, grid))), flush=True)
    save_file(grids, str(root/f"{suite}-grids.safetensors"))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:3]), *sys.argv[3:])
