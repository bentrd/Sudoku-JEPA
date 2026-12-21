# Can a recurrent predictor find alternatives and settle?

The original Sudoku-JEPA often located a cell whose digit could vary across solutions. It sometimes visited several solutions, yet its full hidden state kept changing. A smaller recurrent update on top of the frozen network made exact convergence much more common, including convergence to **wrong** grids.

## Where can the answer vary?

We deliberately made underconstrained inputs by removing clues. A **variable cell** is a blank that takes different digits in at least two valid completions. All completions must respect the clues and every Sudoku constraint.

At pass 16 we ranked blanks by the entropy of their nine digit scores. In **1,011 of 1,080** ambiguous runs (93.6%), the highest-entropy cell was variable. Choosing a blank uniformly would average 34.3%. This measures localization given ambiguity. In a separate comparison, peak entropy was higher on the ambiguous input than on its unique-solution sibling in 850/1,080 cases (78.7%).

In an exploratory subset of 564 runs with no valid output through pass 16, the same test gave the following results.

| Test | Original model | 95% interval | Comparison |
|---|---:|---:|---:|
| Highest-entropy blank is variable | 530/564 (94.0%) | 90.4–97.0% | 46.0% choosing the blank with most legal digits |
| Both leading digits there occur in valid solutions | 414/564 (73.4%) | 67.7–79.0% | 32.2% choosing two locally legal digits at that blank |

The observer calculated entropy from the normalized squared lengths of the nine projected vectors for each cell. The network never received this statistic. The legal-digit comparisons use only exclusions from the givens, with uniform sampling among ties.

## Exploration and convergence

We observed each trajectory for 128 steps. **Exploration** requires two distinct valid grids. A **correct fixed point** requires a valid grid and a bitwise repeat of the entire mutable state on consecutive updates, confirmed with a further update. **Both** requires the second solution to appear strictly before the correct fixed point.

| Predictor | Explored / 1,080 | Both / 1,080 | Correct fixed / 1,440 | Wrong fixed / 1,440 | Still changing / 1,440 |
|---|---:|---:|---:|---:|---:|
| Original | 340 | 0 | 0 | 0 | 1,440 |
| Final-step loss | 75 | 8 | 812 | 193 | 435 |
| Best-step loss | 231 | 37 | 908 | 274 | 258 |
| Local update, best-step loss | 95 | 85 | 1,051 | 270 | 119 |

The first two counts cover ambiguous inputs. The last three include 360 unique-solution controls. The original held valid digits unchanged for the final 64 observations in **1,071** runs despite continued latent movement.

Changing the training loss from final-step to best-step increased exploration by 14.4 percentage points (paired 95% interval 12.1–16.8). It also increased wrong fixed points by 5.6 points (3.1–8.3). The local update achieved both goals most often, in 85 runs across 66 puzzles. **No puzzle met both goals on all five seeds for any predictor.**

<details>
<summary>Design, training and controls</summary>

We evaluated 72 held-out families with seeds 17, 29, 41, 53 and 71. Each family contained four 29-clue siblings formed by deleting different clues from a common 30-clue grid. Enumeration confirmed exactly one, two, three and four solutions. The two-answer siblings differ in at least 12 cells involving at least five digits. Singles stalled on every sibling in the 24-family difficult panel. The main panel had 48 families. A separate 12-family sample informed development with seed 17. The intervals resample complete families 10,000 times within panels, keeping all seeds together. They describe puzzle variation conditional on these seeds.

The original 61,152-parameter student advances all 34,992 hidden values once per pass. The three variants each add a 98-parameter predictor to a frozen student. They use 12 passes of static context, 24 tied convolutions per observation and a mutable state of 729 scalars, one per cell and digit. Each fit used 384 AdamW updates and 768 matched training views per seed. The target was the frozen teacher's full-grid embedding. There were no branching, stopping or validity labels. These research variants differ from the [released solvers](../../).

* **Final-step** (`endpoint`) minimizes masked cosine distance at the fifth training prediction. **Best-step** (`temporal`) minimizes the smallest whole-puzzle distance across five predictions. Both update the scalars after decoding, using the convolution output.
* **Local** updates each scalar before decoding from fixed context and its own previous value. This changes both feedback and readout timing. Positive learned gain and clipping to [−1, 1] drove 99.987% of the scalars to a bound by step 128. Resetting the gain to one reduced repeats from 1,321 to 477. Saturation can explain many repeats without a learned stopping decision.
* **Compute control.** The variants used 3,084 core convolutions each. At the same convolution count, the original explored in 383/1,080 runs when observed every pass and 283/1,080 when sampled at the 128 aligned observations. It still had zero exact fixed points. Seed 29 accounted for 196 of the 383 explorations.

</details>

## Data

[Per-run observations](results/runs.csv) · [Per-seed totals](results/summary.csv) · [Pass 16](results/original_step16.csv) · [Exploratory checks](results/diagnostics.json) · [Intervals](results/intervals.json) · [Compute control](results/depth_summary.csv) · [Gain controls](results/timing.csv)

In the tables, `panel` and `group` identify a family, `index` is the zero-based puzzle within a panel and `count` is the number of solutions. Zero means no observed event in the `first_pass`, `second_pass` and `fixed` columns. In the intervals file, triples give the estimate followed by the lower and upper 95% bounds.

The [intervention study](../interventions/) tests whether changing these competing digit representations changes the next solution.
