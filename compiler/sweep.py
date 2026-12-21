"""Colab controller for a bounded decoder sweep in one exclusive job."""
import json
from pathlib import Path
import shutil
import subprocess
import sys


def sweep(weights, out):
    out.mkdir(exist_ok=False)
    failed = 0
    for precision in ("fp16", "bf16"):
        for batch in (1, 2, 4, 8, 16, 32):
            if shutil.disk_usage(out).free < 12 << 30:
                raise RuntimeError("insufficient free space")
            path = out/f"{precision}-{batch}"
            with (out/"runs.log").open("a") as log:
                rc = subprocess.call([sys.executable, "-B", "build.py", "--weights", weights,
                                      "--out", path, "--batch", str(batch), "--precision", precision],
                                     stdout=log, stderr=log)
            files = list(path.glob("*/report.json"))
            result = json.loads(files[0].read_bytes()) if len(files) == 1 else {}
            msg = [precision, batch, rc, result.get("state", "interrupted")]
            for key in ("native", "onnx", "trt"):
                data = result.get(key, {})
                msg += [data.get("state", key), round(data.get("items_per_second", 0), 3),
                        round(max((p["relative_l2_max"] for p in data.get("parity", [])), default=-1), 6)]
            print(json.dumps(msg), flush=True)
            if rc:
                failed += 1
                if result.get("error") == "OutOfMemoryError" or not result or batch == 1:
                    break
    if failed:
        raise RuntimeError("one or more rejected profiles")


if __name__ == "__main__":
    sweep(Path(sys.argv[1]), Path(sys.argv[2]))
