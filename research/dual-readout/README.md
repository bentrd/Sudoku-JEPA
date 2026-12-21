# Can one state reveal two complete grids?

**Sometimes.** On puzzles where we deliberately removed a clue to allow several answers, two simple readings of the same hidden state could yield different valid completions. The second reading sometimes predicted the exact next grid. It remains unclear whether the network represents two boards separately.

[Verify one state with NumPy](#reproduction) · [Study plan](PROTOCOL.md) · [Fixed-time follow-up](FOLLOWUP.md) · [Data](results)

## One state, two readings

![The ordinary and linear readouts of pass 65 differ by four cells. Both remain stable through pass 107. Solution B first appears as the ordinary output at 109.](two-readouts.svg)

At pass 65 on puzzle 352 (general panel, seed 53), the network displayed A. A linear readout of that **same state** gave B. Both satisfy all 29 givens and every row, column and box. They differ by a swap of 3 and 7 in rows 5–6 and columns 5 and 9. There are four possible completions of this puzzle.

A and B remained readable together for 43 consecutive updates. At pass 108 the ordinary grid became invalid. At 109 it first became B. In a second example, seed 41 on difficult puzzle 322 showed the same A on two visits. The linear readout gave B on passes 57–65 and C on 106–110. The ordinary output reached B at 67 and C at 111. C had appeared earlier in that run. We selected both [examples](results/witnesses.json) after scoring.

## What the observer could see

The original 61,152-parameter student updates 48 values for each of 81 cells and nine digit slots. The ordinary readout picks the largest projected squared norm per cell. The **linear** reader takes a dot product with one shared 48-vector per seed and chooses the maximum independently in each cell. The **pair** reader, our primary test, uses the hidden vectors of the top two digits to decide whether to switch to the runner-up.

These are supervised diagnostic readers, fitted on that seed’s own transitions on 864 earlier inputs. Each reader makes one guess from the current state. No clue mask, change count, previous states, list of answers or validity check enters the guess. Nothing is fed back to the student. A hit requires all 81 digits. The [released Base solver](../../checkpoints/base/) uses different weights and additional feedback.

## The first solution was a poor time to predict the next

Each of five seeds ran on 1,024 held-out puzzles from 256 families. Each family contained siblings with one, two, three and four answers. Of 3,840 ambiguous runs, 3,765 produced a valid A by pass 128. Of those, 1,308 reached a different valid B within the next 128 updates. Invalid intermediate frames were allowed.

| Exact B forecasts | First A | Eight passes before leaving A | Last A before B |
|---|---:|---:|---:|
| Eligible switches | 1,308 | 703 | 1,308 |
| Hidden pair, primary | 56 | 22 | 497 |
| Linear | 0 | 86 | 175 |
| Scores only | 89 | 23 | 505 |
| Calibrated ratio | 81 | 18 | 512 |
| Fixed ratio of 0.2 | 45 | 6 | 369 |
| Shuffled change labels | 0 | 1 | 0 |

At first A, the primary reader recovered **4.3%** of switches (95% family bootstrap interval 3.2–5.4%). Scores alone did better by 2.5 percentage points (1.5–3.5). In the 2,457 ambiguous runs that never switched during the window, the primary reader still produced 92 valid alternatives.

The other two columns use hindsight. The middle one requires A to have remained uninterrupted from arrival. All 86 valid alternative linear readings at that time matched B. The other 617 were invalid. Four-cell changes accounted for 55 of the 86. The last column can include returns to A after invalid frames. [Outcomes by seed, size and timing](results/outcomes.csv) · [Controls](results/anchors.csv) · [Intervals](results/intervals.csv)

## Fixing the time in advance

We chose pass 32 before running [512 new puzzles](FOLLOWUP.md) on the same five students, without refitting. Of 1,920 ambiguous runs, 1,305 showed a valid A with no earlier different solution. A switch had to occur in the next 128 passes.

| Seed | Eligible at 32 | Switched | Linear reading gave another valid grid | Exact next grid |
|---|---:|---:|---:|---:|
| 17 | 302 | 11 | 8 | 7 |
| 29 | 197 | 167 | 0 | 0 |
| 41 | 310 | 97 | 9 | 7 |
| 53 | 215 | 32 | 9 | 7 |
| 71 | 281 | 15 | 20 | 10 |
| **Total** | **1,305** | **322** | **46** | **31** |

The linear reader repeated A 575 times and produced 684 invalid grids. In **46 runs on 42 puzzles** it produced another valid solution. In 31 runs that grid appeared next. The other 15 had no switch in the window. Coverage was **31/322 switches (9.6%)**, including zero of 167 on seed 29.

All 31 hits came from puzzles with three or four answers. Twenty-three changed only four digits. In 19 cases even a hindsight threshold on the runner-up to winner ratio could not have recovered B. A calibrated ratio recovered 25/322, the pair and score-only readers each recovered 24, and the fixed ratio recovered 12. Separately, the retrospective eight-pass analysis yielded 45/314 exact linear hits. [All readers](results/clock.csv) · [Per-run forecasts](results/clock-runs.csv)

We followed all 46 valid alternatives to pass 5,120 as an exploratory check. Of the 15 that had no switch by 160, 14 kept displaying A continuously. One reached a different solution from the prediction at pass 193. In all 15, the two readings eventually stopped showing the original pair. [Extended observations](results/extension.csv)

## Does the reading depend on which solution comes next?

In the main study, 286 runs showed the same A on two visits with different successors. Using the first such pair per run, the pair reader identified **180 of 572** successors at last A and **zero** with targets exchanged. It got both visits right in 41 pairs. The calibrated ratio did even better with 201 correct and 50 pairs. At first arrival, the pair reader scored 39 correct versus 69 exchanged. It can reflect the previous solution.

Seed 29 supplied 245 of the 286 pairs. Repeated visits and seeds on the same puzzles are dependent. Coherent local changes that anticipate the next grid could account for these results. The test cannot distinguish that explanation from separate representations of whole solutions. [Matched visits](results/matches.csv) · [Exchange controls](results/destinations.csv)

## Reproduction

From the repository root with NumPy, [decode the saved pass-65 state](example.py) and verify both solutions. The file contains the hidden tensor and projection weights. The program checks the givens and trajectory only after decoding.

```sh
python research/dual-readout/example.py
```

For MLX on Apple silicon, install the package in a Python 3.12 environment. The scripts use the repository’s memory watchdog and process one seed at a time. To check a single panel, use `--seed 53 --panel general` with the replay command.

```sh
python -m pip install . numpy==2.5.5
python research/dual-readout/refit.py
python research/dual-readout/replay.py
```

[Refit](refit.py) reconstructs the diagnostic coefficients using only earlier trajectories. [Replay](replay.py) checks SHA-256 digests of the ordinary and six forecast grids for all 3,031,040 frames in the three evaluation panels. These are digests of decoded digits. Floating-point differences across devices may affect trajectories. The reference runs used MLX 0.33.0. [Weights and inputs](SHA256SUMS) · [Trajectory digests](data/trajectories.csv)

<details>
<summary>Data conventions and checks</summary>

* [Puzzles](data/puzzles.csv) use 81 row-major digits with zero for blanks. IDs are zero-based within each panel. The four development panels are the previous intervention and autonomy panels. Only general, difficult and clock are evaluation panels here.
* Each held-out family shares a 30-clue anchor. Its four siblings each remove a different clue. Two-answer siblings were deliberately chosen to differ in at least 12 cells and five digits. Independent enumeration checked every answer set. A [family audit](results/clock-separation.json) found no shared solution families under Sudoku symmetries across training, development and held-out groups.
* In [main runs](results/runs.csv), frame numbers start at one, with zero for an absent event. Positive answer IDs index the solution columns. Zero is an invalid forecast, −1 a missing observation. Alternative counts include exact hits. [Durations](results/durations.csv) use time to B for arrival gaps and consecutive joint frames for streaks.
* We replayed without observers and matched all ordinary grids. Independent NumPy decoding matched all seven readings at 4,989 eligible main snapshots and 2,560 fixed-time snapshots. [Main verification](results/verification.json) · [Main replay](results/replay.json)
* Intervals use 10,000 resamples of whole families within each panel, keeping seeds together. They describe puzzle variation for these five students. The shuffled control randomizes changes across givens too and uses a different threshold calibration.

</details>
