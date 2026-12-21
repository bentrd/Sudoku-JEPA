# Research notes

[Solver and checkpoints](../) · [Unique-solution benchmark](../benchmark/) · [Replay a saved state](dual-readout/#reproduction)

A Sudoku puzzle in the [10,000-board benchmark](../benchmark/) has exactly one solution. To study how the network behaves when several answers are possible, we deliberately removed clues from other puzzles. Each **completion** must still fill every row, column and box with 1–9 and preserve every given.

## What changes before a solution switch?

Ordinary output can stay constant while the recurrent state changes. In this selected example, a linear readout of the very same state produced a different complete solution for 43 consecutive updates. The network later displayed that solution.

[![Two complete grids from pass 65 on one deliberately ambiguous puzzle. The four highlighted cells differ.](dual-readout/two-readouts.svg)](dual-readout/)

**How often does this work?** We chose pass 32 in advance for a new panel. Of 1,305 eligible ambiguous runs, 322 switched within 128 more updates. The linear reader produced a different valid grid in 46 runs. In 31 it was the next solution. In the other 15 no switch occurred during the window. It missed every switch on seed 29.

The diagnostic was fitted on earlier model trajectories and had no effect on the recurrence. These findings show what an observer can recover. They leave open whether the model stores separate boards or whether local competition between digits is enough to predict a transition. [Full study, controls and reproducible example](dual-readout/)

## Studies

| Question | Evidence | Main limitation |
|---|---|---|
| [What did training and memory change?](development/) | In all five Base checkpoints, a fitted spatial matrix closely matched the rank-20 projection derived from Sudoku units. Zeroing it reduced correct fixed points from 1,500 to 245 on a development panel. | The encoder already pools by unit. The removal test used a reused panel without retuning. |
| [Does the state reveal which cells are ambiguous?](autonomy/) | At pass 16, the highest-entropy blank was variable in 1,011/1,080 ambiguous runs. The original model visited several solutions in 340 runs. | None of the original runs reached an exact fixed point within 128 passes. A stable display can hide continuing movement. |
| [Can competing digits change what happens next?](interventions/) | Weakening versus reinforcing four current winners changed the switch rate by 9.77 percentage points across 2,108 paired runs. | The experiment identifies an effect of editing the vectors. It cannot establish that the model computes entropy or plans a search. |
| [Can a single state predict the next complete grid?](dual-readout/) | The primary reader recovered 56/1,308 next grids at the first solution. A score-only control recovered 89. A linear reader became useful later. | Forecasts depend strongly on timing, puzzle and seed. |
| [What can motion reveal in a single trajectory?](early-signals/) | In one selected four-answer puzzle, a list of 52 candidates contained the next solution in 16/29 eligible transitions. [Interactive replay](https://bentrd.github.io/Sudoku-JEPA/research/early-signals.html) | The recurrence used engineered fading memory. Transitions on one puzzle are dependent. |

The [development studies](development/) also report variable-depth training, teacher controls, supervised baselines, pointing and Y-Wing probes, puzzle generation and failure cases.

## Which model ran?

* **Released solvers.** Tiny, Base and Large use fitted memory and continuous feedback. They are the models in the [browser](https://bentrd.github.io/Sudoku-JEPA/) and the solving benchmark. Their architectures and calibration differ.
* **Original student.** A frozen 61,152-parameter network updates a hidden tensor with a shared Sudoku convolution and fixed clue input. It has no additional memory, branching routine or validity feedback. The [weights](dual-readout/weights/) differ from released Base. The autonomy study also compares three trained additions to the original network.
* **Earlier case study.** The interactive replay uses a separate checkpoint family with a designed fading trace. Its candidate lists and comparisons among known solutions answer different questions from blind single-grid predictions.

A run pairs one puzzle with one training seed. Five-seed studies use 17, 29, 41, 53 and 71. Multiple runs share puzzles, and related puzzles share solutions. Where reported, bootstrap intervals keep families and seeds together. The results describe these models and panels. The intervention study and earlier steering tests modify copies of model states. The diagnostic readers only observe them.

## Verify the evidence

From the repository root with Python 3.12 and NumPy installed, run the following checks. The first prints two grids from a single saved tensor. The tests verify counts from the published records, compare the fitted spatial matrices with the geometric reference and check the interactive replay.

```sh
python research/dual-readout/example.py
python -m unittest discover -s tests -p test_research.py
python -m unittest discover -s research/early-signals
```

[MLX reproduction](dual-readout/#reproduction) includes the evaluation inputs, frozen checkpoints, external reader fitting and per-frame output checks. Earlier studies provide analysis records at the level indicated in each report.
