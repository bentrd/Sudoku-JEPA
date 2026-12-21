"""Replay the three evaluation panels with the original frozen MLX students."""

import argparse
import csv
import hashlib
from pathlib import Path

import mlx.core as mx
import numpy as np

from sudoku_jepa.guarded import guarded
from sudoku_jepa.model import Core

HERE = Path(__file__).resolve().parent
SEEDS = (17, 29, 41, 53, 71)
PANELS = ("general", "difficult", "clock")
READERS = ("linear", "pair", "scores", "ratio", "fixed", "scrambled")
BATCH = 16


def inputs(panel):
    with (HERE / "data/puzzles.csv").open() as f:
        puzzles = [r for r in csv.DictReader(f) if r["panel"] == panel]
    if not puzzles or [int(r["puzzle"]) for r in puzzles] != list(range(len(puzzles))):
        raise ValueError(f"Unexpected puzzle order for {panel}")
    return np.array([list(r["givens"]) for r in puzzles], dtype=np.uint8)


def load_student(seed):
    student = Core(48)
    student.load_weights(str(HERE / f"weights/{seed}.safetensors"))
    student.eval()
    mx.eval(student.parameters())
    return student


def step_for(model):
    @mx.compile
    def step(state, drive):
        h = model.cell(state + drive)
        z = model.project(h)
        z = z * mx.rsqrt(mx.sum(z * z, axis=(-1, -2), keepdims=True) + 1e-8)
        q = mx.square(z).sum(-1)
        return h, q, (q.argmax(-1) + 1).astype(mx.uint8), mx.isfinite(q).all()

    return step


def reader(weights):
    w = {k: mx.array(v) for k, v in weights.items()}

    @mx.compile
    def read_at(h, q):
        a = q.argmax(-1)
        u = q.max(-1)
        r = mx.where(mx.arange(9) == a[..., None], -1.0, q)
        b = r.argmax(-1)
        v = r.max(-1)
        ratio = v / u
        scores = mx.stack(
            [u, v, ratio, u * u, v * v, u * v, (q * q).sum(-1), mx.ones_like(v)],
            axis=-1,
        )
        win = mx.take_along_axis(h, a[..., None, None], axis=-2).squeeze(-2)
        alt = mx.take_along_axis(h, b[..., None, None], axis=-2).squeeze(-2)
        pair = mx.concatenate([win, alt, mx.ones_like(v)[..., None]], axis=-1)
        guesses = [(h @ w["linear"]).argmax(-1)]
        for mask in (
            pair @ w["pair"] >= w["pair_cut"],
            scores @ w["scores"] >= w["score_cut"],
            ratio >= w["ratio_cut"],
            ratio >= 0.2,
            pair @ w["sham"] >= w["sham_cut"],
        ):
            guesses.append(mx.where(mask, b, a))
        return (mx.stack(guesses, axis=-2) + 1).astype(mx.uint8)

    return read_at


def trajectory(model, step, read_at, grids, passes):
    """The reader has no path back into the state update."""
    h = model.encoder(mx.array(grids, mx.int32))
    drive = 0.35 * model.drive(h)
    mx.eval(h, drive)
    raw = np.empty((len(grids), passes, 81), np.uint8)
    forecasts = np.empty((len(grids), passes, len(READERS), 81), np.uint8)
    for begin in range(0, passes, 8):
        chunk = []
        for _ in range(8):
            h, q, y, ok = step(h, drive)
            chunk.append((y, read_at(h, q), ok))
        digits, predictions, flags = zip(*chunk, strict=True)
        a, b = mx.stack(digits, 1), mx.stack(predictions, 1)
        good = mx.stack(flags).all()
        mx.eval(h, a, b, good)
        if not good.item():
            raise ArithmeticError("Non-finite energy")
        raw[:, begin : begin + 8] = np.asarray(a)
        forecasts[:, begin : begin + 8] = np.asarray(b)
    return raw, forecasts


def verify(seed, panels, manifest):
    model = load_student(seed)
    step = step_for(model)
    with np.load(HERE / f"weights/{seed}.npz") as weights:
        read_at = reader(weights)
    for panel in panels:
        x = inputs(panel)
        expected = manifest[seed, panel]
        passes = int(expected["passes"])
        if x.shape != (512, 81) or passes != (160 if panel == "clock" else 512):
            raise ValueError("Unexpected panel size or duration")
        ordinary, forecasts = hashlib.sha256(), hashlib.sha256()
        for start in range(0, len(x), BATCH):
            a, b = trajectory(model, step, read_at, x[start : start + BATCH], passes)
            ordinary.update(a)
            forecasts.update(b)
        for key, digest in (("ordinary", ordinary), ("predictions", forecasts)):
            if digest.hexdigest() != expected[f"{key}_sha256"]:
                raise ValueError(
                    f"Seed {seed}, {panel}, {key} differs from the reference run"
                )
        print(f"Seed {seed} · {panel} · {len(x) * passes:,} frames matched", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--panel", choices=PANELS)
    args = parser.parse_args()
    with (HERE / "data/trajectories.csv").open() as f:
        manifest = {(int(r["seed"]), r["panel"]): r for r in csv.DictReader(f)}
    for seed in SEEDS if args.seed is None else (args.seed,):
        verify(seed, PANELS if args.panel is None else (args.panel,), manifest)
        mx.clear_cache()


if __name__ == "__main__":
    guarded(main)
