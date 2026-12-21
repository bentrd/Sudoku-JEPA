"""Independent, standard-library checks against the delivered HTML, without MLX."""

import base64
import csv
import itertools
import json
import re
import struct
import unittest
from array import array
from pathlib import Path
from statistics import mean
from sys import byteorder

ROOT = Path(__file__).resolve().parent
REPLAY = ROOT.parents[1] / "docs" / "research" / "early-signals.html"
LABELS = "ABCD"


def floats(text):
    a = array("f")
    a.frombytes(base64.b64decode(text, validate=True))
    if byteorder != "little":
        a.byteswap()
    return a


def single(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def valid(s):
    good = set("123456789")
    for j in range(9):
        if set(s[j * 9 : j * 9 + 9]) != good or set(s[j::9]) != good:
            return False
        start = (j // 3) * 27 + (j % 3) * 3
        if {s[start + i] for i in (0, 1, 2, 9, 10, 11, 18, 19, 20)} != good:
            return False
    return True


def completions(clues):
    """Enumerate without reading the four recorded answers."""
    cells = list(clues)
    peers = []
    for i in range(81):
        row, col = divmod(i, 9)
        first = 27 * (row // 3) + 3 * (col // 3)
        peers.append(
            set(range(row * 9, row * 9 + 9))
            | set(range(col, 81, 9))
            | {first + 9 * r + c for r in range(3) for c in range(3)}
        )

    def search():
        best = None
        choices = set()
        for i, d in enumerate(cells):
            if d != "0":
                continue
            possible = set("123456789").difference(cells[j] for j in peers[i])
            if not possible:
                return
            if best is None or len(possible) < len(choices):
                best, choices = i, possible
        if best is None:
            yield "".join(cells)
            return
        for digit in choices:
            cells[best] = digit
            yield from search()
        cells[best] = "0"

    return set(search())


def independent_events(s):
    """Match complete intervals back from the first frame of each verified arrival."""
    intervals = list(re.finditer(r"([ABCD])\1*", s))
    for src, dst in itertools.pairwise(intervals):
        if src[1] != dst[1]:
            yield src[1], dst[1], src.start() + 1, src.end(), dst.start() + 1


class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        html = REPLAY.read_text(encoding="utf-8")
        data = html.split('type="application/json">')[1].split("</script>")[0]
        cls.db = json.loads(data)
        cls.ans = dict(zip(LABELS, cls.db["ans"], strict=True))
        cls.blanks = [i for i, d in enumerate(cls.db["grid"]) if d == "0"]

    def test_records(self):
        puzzle = json.loads((ROOT / "puzzle.json").read_text())
        self.assertEqual(puzzle, {"clues": self.db["grid"], "solutions": self.ans})
        self.assertEqual(completions(puzzle["clues"]), set(self.ans.values()))
        events = {k: v["events"] for k, v in self.db["runs"].items()}
        self.assertEqual(
            json.loads((ROOT / "evidence.json").read_text()),
            {"events": events, "leads": self.db["stats"]},
        )
        for filename, key in [("switches.csv", "rows"), ("episodes.csv", "episodes")]:
            expected = [
                {k: "" if v is None else str(v) for k, v in record.items()}
                for record in self.db[key]
            ]
            with (ROOT / filename).open(newline="") as stream:
                self.assertEqual(list(csv.DictReader(stream)), expected)

    def test_all_frames(self):
        self.assertEqual(list(self.db["runs"]), ["17", "29", "41", "53", "71"])
        self.assertEqual(len(self.blanks), 52)
        self.assertTrue(all(valid(b) for b in self.ans.values()))
        tag = {b: l for l, b in self.ans.items()}
        for run in self.db["runs"].values():
            self.assertEqual(len(run["pred"]), 640)
            self.assertEqual(set(run["labels"]), set("ABCD."))
            scores = floats(run["scores"])
            motion = floats(run["speed"])
            self.assertEqual((len(scores), len(motion)), (640 * 729, 640 * 81))
            self.assertEqual(len(run["coords"]), 640)
            self.assertTrue(0.85 < sum(run["fraction"]) < 1)
            for t, board in enumerate(run["pred"]):
                cur = run["labels"][t]
                self.assertEqual(valid(board), cur != ".")
                self.assertEqual(tag.get(board, "."), cur)
                ranking = {}
                order = {"Motion": {}, "Gap": {}}
                for i, d in enumerate(self.db["grid"]):
                    if d != "0":
                        self.assertEqual(board[i], d)
                        continue
                    a = t * 729 + 9 * i
                    vals = scores[a : a + 9]
                    best, second = sorted(range(9), key=vals.__getitem__, reverse=True)[
                        :2
                    ]
                    self.assertEqual(str(best + 1), board[i])
                    ranking[i] = str(second + 1)
                    order["Gap"][i] = single(vals[best] - vals[second])
                    order["Motion"][i] = -motion[t * 81 + i]
                for name, metric in order.items():
                    found = []
                    if cur != ".":
                        idx = sorted(self.blanks, key=metric.__getitem__)
                        for letter, other in self.ans.items():
                            if letter == cur:
                                continue
                            # Independent equivalent test, without generating candidate boards.
                            mask = {i for i in self.blanks if board[i] != other[i]}
                            if mask == set(idx[: len(mask)]) and all(
                                other[i] == ranking[i] for i in mask
                            ):
                                found.append(letter)
                    self.assertEqual("".join(found) or ".", run["extra"][name][t])

    def test_switch_counts(self):
        self.assertEqual(
            sum(
                len(list(independent_events(r["labels"])))
                for r in self.db["runs"].values()
            ),
            42,
        )
        for record in self.db["stats"]:
            lead = record["lead"]
            n = hit = gap = motion = unseen = 0
            for seed, run in self.db["runs"].items():
                scores = floats(run["scores"])
                for src, dst, start, end, arrival in independent_events(run["labels"]):
                    t = end - lead
                    if t - 8 < start - 1:
                        continue
                    n += 1
                    unseen += int(dst not in run["labels"][: t + 1])
                    gap += int(run["extra"]["Gap"][t] == dst)
                    motion += int(run["extra"]["Motion"][t] == dst)
                    (row,) = [
                        r
                        for r in self.db["rows"]
                        if r["seed"] == int(seed)
                        and r["sample"] == t + 1
                        and r["lead"] == lead
                    ]
                    self.assertEqual(
                        (row["source"], row["target"], row["arrival"]),
                        (src, dst, arrival),
                    )
                    rises = {}
                    for key, alt in self.ans.items():
                        if key == src:
                            continue
                        delta = []
                        for i, c in enumerate(self.ans[src]):
                            if alt[i] == c:
                                continue
                            j = t * 729 + 9 * i - 1
                            a, b = j + int(alt[i]), j + int(c)
                            delta.append(
                                scores[a]
                                - scores[b]
                                - scores[a - 5832]
                                + scores[b - 5832]
                            )
                        rises[key] = mean(delta)
                    winner = max(rises, key=rises.get)
                    self.assertEqual(winner, row["mover"])
                    hit += int(winner == dst)
            self.assertEqual(
                (n, hit, gap, motion, unseen),
                tuple(
                    record[k]
                    for k in ("n", "mover", "recovered", "motion_grid", "first_visit")
                ),
            )

    def test_reported_example(self):
        r = self.db["runs"]["29"]
        self.assertEqual(r["labels"][183:292], "A" * 105 + "...C")
        self.assertNotIn("C", r["labels"][:291])
        for name, first in [("Gap", 246), ("Motion", 229)]:
            self.assertEqual(
                r["extra"][name][first - 2 : 288], "." + "C" * (289 - first)
            )
        self.assertEqual(
            [
                sum(a != b for a, b in zip(s, self.ans["A"], strict=True))
                for s in r["pred"][287:292]
            ],
            [0, 1, 2, 3, 4],
        )
        self.assertEqual(
            [i for i in self.blanks if self.ans["A"][i] != self.ans["C"][i]],
            [27, 31, 36, 40],
        )

    def test_episodes(self):
        for method in ["Gap", "Motion"]:
            for seed, r in self.db["runs"].items():
                replay = ["."] * 640
                for p in self.db["episodes"]:
                    if p["method"] != method or str(p["seed"]) != seed:
                        continue
                    for t in range(p["start"] - 1, p["end"]):
                        self.assertEqual(r["labels"][t], p["source"])
                        self.assertEqual(replay[t], ".")
                        replay[t] = p["alternate"]
                    other = [x for x in LABELS if x != p["source"]]
                    self.assertEqual(
                        next((x for x in r["labels"][p["end"] :] if x in other), ""),
                        p["upcoming"],
                    )
                    self.assertEqual(
                        next(
                            (
                                x
                                for x in r["labels"][: p["start"] - 1][::-1]
                                if x in other
                            ),
                            "",
                        ),
                        p["previous"],
                    )
                self.assertEqual("".join(replay), r["extra"][method])


if __name__ == "__main__":
    unittest.main()
