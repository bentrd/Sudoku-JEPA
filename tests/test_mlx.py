"""Reproduce a held-out puzzle with all ten checkpoints in separate processes."""

import unittest
from functools import partial

import numpy as np

from sudoku_jepa import load, solve
from sudoku_jepa.checkpoint import SEEDS
from sudoku_jepa.cli import _consistent
from sudoku_jepa.guarded import guarded

PUZZLE = (
    "620431000030982004000057000061070398003000006050326700006009032010240800700800050"
)
SOLUTION = (
    "627431985135982674894657213261574398473198526958326741586719432319245867742863159"
)


def _check_student(name, seed):
    model = load(name, seed)
    grid = np.array(list(PUZZLE), dtype=np.uint8)
    result = solve(model, [grid], limit=64, trace=64)
    np.testing.assert_array_equal(result["verified"], [True])
    np.testing.assert_array_equal(result["answer"][0], list(map(int, SOLUTION)))
    np.testing.assert_equal(len(result["trace"]), result["steps"][0])
    np.testing.assert_equal(result["trace"][-1]["grid"], SOLUTION)
    np.testing.assert_equal(result["trace"][-1]["rms"], 0)
    for frame in result["trace"]:
        digits = np.array(list(frame["grid"]), dtype=np.uint8)
        np.testing.assert_array_equal(digits[grid != 0], grid[grid != 0])
        np.testing.assert_equal(len(frame["margins"]), 81)

    short = solve(model, [grid], limit=1)
    np.testing.assert_array_equal(short["verified"], [False])
    np.testing.assert_equal(short["steps"][0], 0)
    np.testing.assert_array_equal(short["answer"], 0)
    np.testing.assert_equal(
        "".join(map(str, short["last"][0])), result["trace"][0]["grid"]
    )


class InferenceTests(unittest.TestCase):
    def test_checkpoints(self):
        for name in ("tiny", "base"):
            for seed in SEEDS:
                with self.subTest(model=name, seed=seed):
                    guarded(partial(_check_student, name, seed))

    def test_invalid_input(self):
        for puzzle in ([0] * 80, [-1] * 81, [10] * 81):
            with self.assertRaises(ValueError):
                solve(None, [puzzle])
        for cell in (8, 72, 10):
            grid = [0] * 81
            grid[0] = grid[cell] = 9
            self.assertFalse(_consistent(grid))


if __name__ == "__main__":
    unittest.main()
