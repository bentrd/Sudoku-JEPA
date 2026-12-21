"""Pack the published checkpoints for the browser. Requires Python 3.10+ and NumPy."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (17, 29, 41, 53, 71)
COUNTS = {"tiny": 9684, "base": 79388, "large": 994580}


def layout(model):
    """Tensor order in the headerless, little-endian float32 files."""
    w = {"tiny": 16, "base": 48, "large": 192}[model]
    fields = {
        "encoder.stem.weight": (w, 2),
        "encoder.stem.bias": (w,),
        "encoder.symbols": (9, w),
    }
    for layer in ("encoder.layers.0", "encoder.layers.1", "encoder.layers.2", "cell"):
        fields[f"{layer}.mix.weight"] = (w, 6 * w)
        fields[f"{layer}.mix.bias"] = (w,)
        fields[f"{layer}.norm.weight"] = (w,)
        fields[f"{layer}.norm.bias"] = (w,)
    for layer in ("drive", "project"):
        fields[f"{layer}.weight"] = (w, w)
        fields[f"{layer}.bias"] = (w,)
    fields.update(feedback=(8,), kernel=(3,), keys=(9, 9 * w), values=(9, 9 * w))
    if model == "tiny":
        fields.update(spatial=(6,), modulation=(3,))
    elif model == "large":
        fields.update(spatial=(6,), motion=(3,))
    else:
        fields.update(residual=(81, 81), templates=(9, 9 * w))
    return fields


def read_student(path):
    """Read the Base checkpoint's contiguous F32 Safetensors payload."""
    raw = path.read_bytes()
    start = 8 + int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:start])
    header.pop("__metadata__", None)
    data = memoryview(raw)[start:]
    tensors = {}
    offset = 0
    for name in sorted(header, key=lambda k: header[k]["data_offsets"][0]):
        field = header[name]
        lo, hi = field["data_offsets"]
        if field["dtype"] != "F32" or lo != offset or not lo < hi <= len(data):
            raise ValueError(f"{path}: invalid tensor {name}")
        tensors[name] = np.frombuffer(data[lo:hi], "<f4").reshape(field["shape"])
        offset = hi
    if offset != len(data):
        raise ValueError(f"{path}: trailing data")
    return tensors


def load(folder, model, seed):
    if model in ("tiny", "large"):
        with np.load(folder / "model.npz", allow_pickle=False) as archive:
            return dict(archive)

    student = json.loads((folder / "student.json").read_bytes())
    basin = json.loads((folder / "basin.json").read_bytes())
    if student["seed"] != seed or basin["seed"] != seed:
        raise ValueError(f"{folder}: seed mismatch")
    params = basin["params"]
    with np.load(folder / "bank.npz", allow_pickle=False) as bank:
        return {
            **read_student(folder / "student.safetensors"),
            **bank,
            "templates": np.load(folder / "templates.npy", allow_pickle=False),
            "feedback": np.array(student["weights"], "<f4"),
            "kernel": np.array(
                [params[k] for k in ("scale", "power", "sharpness")], "<f4"
            ),
        }


def pack(folder, model, seed):
    fields = layout(model)
    tensors = load(folder, model, seed)
    if fields.keys() != tensors.keys():
        raise ValueError(f"{folder}: unexpected tensor list")
    payload = bytearray()
    for name, shape in fields.items():
        a = tensors[name]
        if a.shape != shape or a.dtype != "<f4" or not np.isfinite(a).all():
            raise ValueError(f"{folder}: invalid tensor {name}")
        payload.extend(a.tobytes(order="C"))
    if len(payload) != 4 * COUNTS[model]:
        raise ValueError(f"{folder}: wrong payload size")
    return bytes(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify without writing")
    args = parser.parse_args()
    files = {
        f"{model}-{seed}.bin": pack(
            ROOT / "checkpoints" / model / str(seed), model, seed
        )
        for model in COUNTS
        for seed in SEEDS
    }
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    files["manifest.json"] = (
        json.dumps(hashes, indent=2, sort_keys=True) + "\n"
    ).encode()
    out = ROOT / "docs" / "models"
    if not args.check:
        out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        path = out / name
        if not args.check:
            path.write_bytes(data)
        if path.read_bytes() != data:
            raise SystemExit(f"File differs from checkpoint: {path}")
    print(f"Verified {len(hashes)} browser models")


if __name__ == "__main__":
    main()
