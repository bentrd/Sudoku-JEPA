"""Run one puzzle with a released Sudoku-JEPA checkpoint."""

import argparse
import json
from functools import partial

import numpy as np

from .checkpoint import SEEDS, load
from .guarded import guarded
from .inference import LIMIT, solve


def _consistent(grid):
    board = np.asarray(grid).reshape(9, 9)
    boxes = board.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(9, 9)
    for unit in np.concatenate([board, board.T, boxes]):
        digits = unit[unit != 0]
        if len(set(digits)) != len(digits):
            return False
    return True


def _run(args, grid):
    model = load(args.model, args.seed, root=args.checkpoints)
    result = solve(model, [grid], limit=args.limit, trace=args.trace)
    prediction = result["answer"][0]
    fixed = bool(result["verified"][0])
    output = {
        "model": args.model,
        "seed": args.seed,
        "fixed": fixed,
        "pass": int(result["steps"][0]) if fixed else None,
        "valid": fixed and _consistent(prediction),
        "grid": "".join(map(str, prediction)) if fixed else None,
    }
    if args.trace:
        output["trace"] = result["trace"]
    print(json.dumps(output, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "grid", help="81 digits in row order, with zeros or dots for blanks"
    )
    parser.add_argument("--model", choices=("tiny", "base"), default="base")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=17)
    parser.add_argument("--checkpoints", default="checkpoints")
    parser.add_argument(
        "--limit", type=int, default=LIMIT, help="maximum recurrent passes"
    )
    parser.add_argument(
        "--trace", type=int, default=0, help="include the first N predictions"
    )
    args = parser.parse_args()
    text = args.grid.replace(".", "0")
    if len(text) != 81 or not text.isascii() or not text.isdigit():
        parser.error("Expected 81 digits or dots")
    grid = list(map(int, text))
    if not _consistent(grid):
        parser.error("Duplicate givens in a row, column or box")
    if not (1 <= args.limit <= LIMIT and 0 <= args.trace <= args.limit):
        parser.error(f"Require 1 ≤ limit ≤ {LIMIT} and 0 ≤ trace ≤ limit")
    guarded(partial(_run, args, grid))
