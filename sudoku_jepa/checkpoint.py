"""Verify one frozen student and reconstruct its latent memory."""

import hashlib
import json
from pathlib import Path

import numpy as np

SEEDS = (17, 29, 41, 53, 71)
BASE_FILES = (
    "student.json",
    "student.safetensors",
    "templates.npy",
    "basin.json",
    "bank.npz",
)


def _relations():
    """Six unordered pairs of axis distances: same, same group, different group."""
    cells = np.arange(81)

    def distance(axis):
        return (axis[:, None] != axis).astype(int) + (axis[:, None] // 3 != axis // 3)

    r, c = distance(cells // 9), distance(cells % 9)
    hi = np.maximum(r, c)
    return hi * (hi + 1) // 2 + np.minimum(r, c)


def _check_files(root, folder, files):
    hashes = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        hashes[name] = digest
    for name in files:
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes.get(
            path.relative_to(root).as_posix()
        ):
            raise ValueError(f"Checkpoint checksum mismatch: {path}")


def load(model="base", seed=17, *, root="checkpoints"):
    """Load one release from root/{tiny,base}/SEED. Run inside guarded()."""
    if model not in ("tiny", "base") or seed not in SEEDS:
        raise ValueError("Unknown model or seed")
    root = Path(root)
    folder = root / model / str(seed)
    _check_files(root, folder, ("model.npz",) if model == "tiny" else BASE_FILES)

    import mlx.core as mx
    from mlx.utils import tree_flatten

    from .model import Core, Predictor

    core = Core(width=16 if model == "tiny" else 48)
    if model == "tiny":
        with np.load(folder / "model.npz", allow_pickle=False) as archive:
            data = dict(archive)
        core.load_weights(
            [(k, mx.array(data.pop(k))) for k, _ in tree_flatten(core.parameters())]
        )
        data["residual"] = data.pop("spatial")[_relations()]
    else:
        student = json.loads((folder / "student.json").read_text())
        basin = json.loads((folder / "basin.json").read_text())
        if (
            student["seed"] != seed
            or basin["seed"] != seed
            or student["model"]["width"] != 48
        ):
            raise ValueError("Incorrect Base checkpoint")
        core.load_weights(str(folder / "student.safetensors"))
        with np.load(folder / "bank.npz", allow_pickle=False) as archive:
            data = dict(archive)
        data["templates"] = np.load(folder / "templates.npy", allow_pickle=False)
        data["feedback"] = np.array(student["weights"], np.float32)
        data["kernel"] = [basin["params"][k] for k in ("scale", "power", "sharpness")]
    core.eval()
    return Predictor(core, **data)
