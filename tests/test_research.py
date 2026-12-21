"""Recount the published evidence without running a model."""

import csv
import hashlib
import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"
DUAL = RESEARCH / "dual-readout"
SEEDS = {"17", "29", "41", "53", "71"}


def rows(path):
    with (RESEARCH / path).open(newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


class ResearchTests(unittest.TestCase):
    def test_base_spatial_matrix(self):
        row, col = divmod(np.arange(81), 9)
        box = 3 * (row // 3) + col // 3
        x = np.concatenate(
            [np.eye(9)[unit] - 1 / 9 for unit in (row, col, box)], axis=1
        )
        self.assertEqual(np.linalg.matrix_rank(x), 20)
        projector = x @ np.linalg.pinv(x, rcond=1e-10)
        report = list(rows("development/spatial.csv"))
        self.assertEqual({r["seed"] for r in report}, SEEDS)
        for r in report:
            path = ROOT / "checkpoints/base" / r["seed"] / "bank.npz"
            with np.load(path) as bank:
                error = np.linalg.norm(bank["residual"] - projector) / np.linalg.norm(
                    projector
                )
            self.assertAlmostEqual(
                error, float(r["relative_frobenius_error"]), places=10
            )
            self.assertLess(error, 1e-4)
        self.assertEqual(sum(int(r["zeroed_correct_fixed"]) for r in report), 245)

    def test_localization_and_convergence(self):
        ranked = list(rows("autonomy/results/original_step16.csv"))
        early = [r for r in ranked if r["before_first"] == "True"]
        self.assertEqual(
            (len(ranked), sum(int(r["hit"]) for r in ranked)), (1080, 1011)
        )
        self.assertEqual((len(early), sum(int(r["hit"]) for r in early)), (564, 530))
        totals = Counter()
        for r in rows("autonomy/results/runs.csv"):
            for key in ("explored", "joint", "fixed_correct"):
                totals[r["arm"], key] += r[key] == "True"
        self.assertEqual(totals["original", "explored"], 340)
        self.assertEqual(totals["local", "joint"], 85)
        self.assertEqual(totals["original", "fixed_correct"], 0)

    def test_intervention_windows(self):
        records = list(rows("interventions/results/switches.csv"))
        ambiguous = [r for r in records if int(r["count"]) > 1]
        anchors = [r for r in ambiguous if int(r["first"]) > 0]
        self.assertEqual(
            (len(records), len(ambiguous), len(anchors)), (2880, 2160, 2108)
        )
        self.assertEqual(sum(int(r["natural_visits"]) >= 2 for r in ambiguous), 774)
        for arm, expected in (("clean_1", 750), ("soft_4", 882), ("strong_4", 676)):
            self.assertEqual(sum(0 < int(r[arm]) <= 128 for r in anchors), expected)

    def test_readout_files_and_examples(self):
        for entry in (DUAL / "SHA256SUMS").read_text().splitlines():
            digest, name = entry.split()
            self.assertEqual(
                hashlib.sha256((DUAL / name).read_bytes()).hexdigest(), digest
            )
        traces = json.loads((DUAL / "results/witnesses.json").read_text())
        puzzles = {
            (r["panel"], int(r["puzzle"])): r
            for r in rows("dual-readout/data/puzzles.csv")
        }
        for trace in traces:
            puzzle = puzzles[trace["panel"], trace["puzzle"]]
            self.assertEqual(puzzle["givens"], trace["grid"])
            solutions = {puzzle[f"solution_{i}"] for i in range(1, 5)} - {""}
            a, b = trace["ordinary"], trace["linear"]
            for window in trace["windows"]:
                start, stop = window["start"] - 1, window["last"]
                self.assertIn(window["a"], solutions)
                self.assertIn(window["b"], solutions)
                self.assertNotEqual(window["a"], window["b"])
                self.assertEqual(set(a[start:stop]), {window["a"]})
                self.assertEqual(set(b[start:stop]), {window["b"]})
                arrival = next(
                    i
                    for i in range(start, len(a))
                    if a[i] in solutions and a[i] != window["a"]
                )
                self.assertEqual(
                    (arrival + 1, a[arrival]), (window["arrival"], window["b"])
                )
        with np.load(DUAL / "data/pass65.npz") as f:
            h = f["state"].astype(float)
            energy = np.square(h @ f["projection"].T + f["bias"]).sum(-1)
            logits = h @ f["readout"]
        selected = next(t for t in traces if t["seed"] == 53)
        for key, scores in (("ordinary", energy), ("linear", logits)):
            digits = "".join(map(str, scores.argmax(-1) + 1))
            self.assertEqual(selected[key][64:107], [digits] * 43)

    def test_readout_denominators(self):
        grouped = defaultdict(Counter)
        for r in rows("dual-readout/results/runs.csv"):
            if int(r["B"]) > 0:
                d = grouped[r["head"]]
                d["switches"] += 1
                d["first"] += r["first_id"] == r["B"]
                d["eligible"] += int(r["lead8_id"]) >= 0
                d["eight"] += r["lead8_id"] == r["B"]
        self.assertEqual(grouped["pair"]["switches"], 1308)
        self.assertEqual(grouped["pair"]["first"], 56)
        self.assertEqual(grouped["scores"]["first"], 89)
        self.assertEqual(grouped["linear"]["eligible"], 703)
        self.assertEqual(grouped["linear"]["eight"], 86)

    def test_fixed_time_replication(self):
        d = defaultdict(Counter)
        for r in rows("dual-readout/results/clock-runs.csv"):
            if r["head"] != "linear" or r["clean"] != "1" or int(r["k"]) == 1:
                continue
            counts = d[r["seed"]]
            counts["eligible"] += 1
            counts["switches"] += int(r["B"]) > 0
            counts["alternatives"] += r["prediction"] not in ("0", r["at32"])
            counts["hits"] += int(r["B"]) > 0 and r["prediction"] == r["B"]
        self.assertEqual(set(d), SEEDS)
        self.assertEqual(d["29"]["hits"], 0)
        self.assertEqual(
            sum(d.values(), Counter()),
            Counter(eligible=1305, switches=322, alternatives=46, hits=31),
        )
