"""Decode one state in NumPy. No recurrence, clue mask, or answer bank."""

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def decode():
    with np.load(HERE / "data/pass65.npz") as f:
        h = f["state"].astype(np.float64)
        # Normalization divides all nine scores by the same positive factor.
        energy = np.square(h @ f["projection"].T + f["bias"]).sum(-1)
        linear = h @ f["readout"]
    return energy.argmax(-1) + 1, linear.argmax(-1) + 1


def valid(digits, givens):
    grid = digits.reshape(9, 9)
    boxes = grid.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(9, 9)
    return all(
        np.all(np.sort(units, axis=1) == np.arange(1, 10))
        for units in (grid, grid.T, boxes)
    ) and np.all((givens == 0) | (digits == givens))


def main():
    a, b = decode()
    # Only now check the puzzle constraints and compare to the later trajectory.
    with (HERE / "data/puzzles.csv").open() as f:
        row = next(
            r
            for r in csv.DictReader(f)
            if r["panel"] == "general" and r["puzzle"] == "352"
        )
    givens = np.array(list(row["givens"]), dtype=int)
    if not valid(a, givens) or not valid(b, givens) or np.array_equal(a, b):
        raise ValueError("Expected distinct completions of the same puzzle")
    traces = json.loads((HERE / "results/witnesses.json").read_text())
    run = next(
        t
        for t in traces
        if t["seed"] == 53 and t["panel"] == "general" and t["puzzle"] == 352
    )
    current, forecast = ("".join(map(str, grid)) for grid in (a, b))
    if (
        run["grid"] != row["givens"]
        or run["ordinary"][64:107] != [current] * 43
        or run["linear"][64:107] != [forecast] * 43
        or run["ordinary"].index(forecast) != 108
    ):
        raise ValueError("Recorded trajectory differs")
    print("Ordinary      Linear")
    for left, right in zip(a.reshape(9, 9), b.reshape(9, 9), strict=True):
        print("".join(map(str, left)), "   ", "".join(map(str, right)))
    print("Both grids satisfy all clues and constraints.")
    print("The linear reading first appears as ordinary output at pass 109.")


if __name__ == "__main__":
    main()
