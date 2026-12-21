# Early signals of a solution switch

[Open the interactive replay](https://bentrd.github.io/Sudoku-JEPA/research/early-signals.html) · [Puzzle and completions](puzzle.json) · [Switch records](switches.csv)

**On one deliberately ambiguous puzzle, changes in the hidden state sometimes identified the next solution before the displayed digits changed.** The effect was concentrated in small swaps. We selected puzzle 361 because all five runs visited all four valid completions of its 29 clues. This case study uses an engineered memory trace and is separate from the benchmark of uniquely solvable puzzles.

## One transition

On seed 29, grid A stayed on screen from pass 184 through 288. Starting at pass 229, the four blanks with the most hidden movement were precisely the four cells where A and C differ. Replacing their digits with the second-ranked choices produced C, swapping 8 and 9 in rows 4–5 and columns 1 and 5. The same reconstruction worked at every pass through 288. The ordinary output became invalid for three passes and first reached C at pass 292.

In the replay, select **29**, **By motion** and **A + C · 229–288**. **Show grid C** overlays the reconstructed grid. The original prediction remains unchanged.

## What did the tests measure?

We counted 42 transitions to a different valid solution, skipping invalid frames. For the main comparison we sampled eight passes before the displayed grid first changed. Measuring a trend required another eight earlier passes on that same grid. This left 29 eligible switches. The timing was determined retrospectively.

| Test at that pass | Next grid identified | Information available |
|---|---:|---|
| Most frequent successor in the other four seeds | 19/29 | Other runs on the same puzzle |
| Nearest solution by number of changed cells | 20/29 | All solutions |
| Largest rise in relative digit scores | 27/29 | All solutions and two frames eight updates apart |
| Reconstruction by score gap | 10/29 | Current scores, givens and a validity check |
| Reconstruction by motion, exploratory | 16/29 | Current scores, hidden movement, givens and a validity check |

**Choosing among known solutions.** For each alternative, we averaged its digit score minus the current digit score over the cells where those two grids differ. The largest increase in this margin predicted the next grid 27 times. Simply taking the highest current margin also scored 27/29.

**Generating alternatives.** We ranked the 52 blanks by the smallest gap between the two leading scores or by the greatest mean squared change in the cell’s 432 hidden values since the preceding pass. We replaced the first blank with its runner-up digit, then the first two, and so on. Each method generated **52 candidate grids** without the answer list or a hint about the changed cells. A separate Sudoku check retained valid completions. A hit means the next solution was among the guesses.

Motion recovered 16 of 21 transitions involving four or six cells and none of eight larger transitions. Both methods recovered 8 of 13 first visits to a solution. Across the entire replay, motion found [62 stretches](episodes.csv) with an extra valid grid. It matched the next solution in 40 and the preceding solution in 40, with 19 in both groups.

These are dependent observations on one selected puzzle. The analysis cannot predict when a switch will occur or establish that the network stores two complete solutions independently.

## Data and verification

Five frozen recurrent checkpoints ran for 640 passes each, with seeds 17, 29, 41, 53 and 71. Each update subtracted 0.19 times an exponentially smoothed trace of the change from the initial state, centered across digit slots. The trace update rate was 0.004. The displayed grid preserved the givens and selected the highest cosine similarity to a digit template in each blank. No analysis results entered the recurrence.

The [capture audit](audit.json) records checkpoint and source hashes. All 3,200 displayed boards, movement values and alignment measurements matched the archived trajectories on replay. The 3D view uses principal components fit separately to each full run, including future frames. It serves only as a visualization.

The [analysis plan](PLAN.md) preceded the motion follow-up. [Detailed counts](evidence.json) include results by seed and lead time. The [standalone replay](../../docs/research/early-signals.html) embeds the recorded scores and movement values. From the repository root, verify the four completions, every frame, the reconstructed alternatives and switch counts with Python 3.10+ and the standard library.

```sh
python3 -m unittest discover -s research/early-signals -v
```
