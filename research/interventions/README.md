# Does competition between digits affect the next solution?

**Changing four hidden digit vectors altered how often the frozen network reached another solution.** Weakening the current winners produced 882 switches in 2,108 runs. Reinforcing the same winners produced 676. The immediate grid stayed identical in both conditions.

## What counted as a switch?

We deliberately removed clues to create inputs with multiple valid completions. A switch means the network produced a second, different 81-digit grid satisfying all clues and every Sudoku constraint. Invalid intermediate grids were allowed.

The five original 61,152-parameter students each ran on 576 new inputs. In 256 uninterrupted passes, **774 of 2,160** ambiguous puzzle–seed runs visited at least two solutions, and 307 visited every solution. These trajectories used only the original recurrence, with no validity feedback, stopping rule, retries or added memory.

For the intervention, we needed a common starting state. We took the first valid grid A if it appeared by pass 128, which excluded 52 ambiguous runs. We copied the state at A and observed the **next 128 updates** in each condition. All unmodified copies reproduced their original continuations exactly. This shorter, aligned window contained 750 spontaneous switches.

## Changing the state while preserving the displayed digits

We ranked blanks by the entropy of their nine normalized projected digit energies. At the top four blanks we moved each winning vector toward a tie with its runner-up, or the same distance in the opposite direction. We never supplied future grids or solution counts to the network. The edits were one-time experiments on copies.

| Training seed | Eligible | Unmodified | Weaken winners | Reinforce winners | Suppress runners-up |
|---|---:|---:|---:|---:|---:|
| 17 | 425 | 47 | 84 | 33 | 7 |
| 29 | 419 | 374 | 375 | 371 | 366 |
| 41 | 424 | 141 | 154 | 134 | 126 |
| 53 | 416 | 126 | 144 | 108 | 64 |
| 71 | 424 | 62 | 125 | 30 | 18 |
| **Total** | **2,108** | **750** | **882** | **676** | **581** |

Weakening versus reinforcing increased the switch rate by **9.77 percentage points** (paired 95% interval 8.44–11.13). Differences ranged from 0.95 points on seed 29 to 22.41 on seed 71. Excluding seed 29 gave 11.96 points.

Three controls help interpret the effect.

* **Location.** At blanks ranked 27–30, similar edits yielded 750 versus 751 switches. Two edits at the top four cells that preserved the winners' scores while matching the displacement lengths yielded 746 and 740.
* **Propagation.** After one update, we restored all hidden values at the four edited cells to their unmodified values at that step. Only differences elsewhere remained. The switch counts were still 881 versus 675.
* **Runner-up.** Suppressing just the four runners-up removed 181 spontaneous switches and added 12. Matched changes preserving their immediate scores yielded 767 and 787 switches. The suppression effect narrowed over time on seed 29, from 70 versus 33 switches by update 16 to 374 versus 366 by update 128. A missed switch can reflect a delay.

The intervention provides evidence that local digit competition influences the trajectory. The entropy statistic was computed by an observer. It predicted switching only weakly, ranking the switching run higher in 56.1% of matched pairs. Altering hidden vectors can also change other information and move the state outside its usual distribution. These results leave open whether the model explicitly represents uncertainty or deliberately branches.

<details>
<summary>Design, intervention labels and additional checks</summary>

The 144 held-out families comprised 80 in the replication panel and 64 in the challenge panel, where singles stalled on all siblings. Each family had four 29-clue inputs obtained by deleting different clues from a common 30-clue grid. Enumeration confirmed exactly one, two, three and four answers. The two-answer siblings differ in at least 12 cells involving at least five digits. Interventions were developed on a separate set of 192 inputs using seed 17. Among 687 unique-solution controls that reached A by pass 128, the unmodified, weakened and reinforced copies finished the aligned window on valid grids in 644, 647 and 645 cases, respectively.

Entropy uses the squared projected lengths normalized to sum to one per cell. For the matched ranking, pairs share seed, panel and answer count. Ties split credit. The paired intervals use 10,000 bootstrap resamples of complete families within each panel, keeping seeds, exclusions and interventions together. They describe variation over puzzles for these five seeds. The comparisons have no multiple-testing adjustment.

The suffix gives the number of edited cells. The `peer-` prefix indicates restoration of the edited cells after one ordinary update.

| Label | Change to the copy at A |
|---|---|
| `clean_1` | No edit |
| `soft`, `strong` | Move the winning slot vector 85% of the way to a tie along the line toward the mean of the lowest seven vectors, or the same distance away |
| `iso`, `other` | Match winner edit lengths and preserve projected energies |
| `lowsoft`, `lowstrong` | Edit ranks 27–30 with distances capped to retain the winning digit |
| `erase` | Replace the runner-up vector with the mean of the lowest seven |
| `sham`, `mirror` | Match runner-up edit lengths and preserve projected energies |
| `both` | Weaken winners and suppress runners-up |
| `swap`, `tail` | Exchange ranks two and three, or the pair among ranks three through nine with the closest displacement |

The swaps differed in magnitude. Among just 42 cases matched within 10% of displacement, each swap yielded ten switches. In a separate forced-choice check on 593 spontaneous switches with at least three solutions, an observer given all other solutions ranked the next grid first 65.4% of the time using summed log digit energies. The nearest grid by Hamming distance scored 62.6%, with ties splitting credit. The paired difference was inconclusive (95% interval −0.14 to +5.77 percentage points).

</details>

## Data

[Individual switch times](results/switches.csv) · [Unmodified trajectories](results/natural.csv) · [Per-seed totals](results/summary.csv) · [Paired effects](results/effects.csv) · [Timing](results/timings.csv) · [Matched ranking](results/association.csv) · [Subsets](results/subsets.csv) · [Runner-up specificity](results/specificity.csv) · [Forced choice](results/choice.csv)

In `switches.csv`, filter to `count > 1` and `first > 0` for the paired comparison. Each row represents one puzzle and seed. The `first` column gives the pass where A appeared, or zero if absent by 128. Each condition gives the first switch relative to A (1–128), zero for no switch, or a blank for excluded runs. The `natural_visits` count covers all 256 unmodified passes. Family and puzzle indices are local to the panel. In `effects.csv`, rates and intervals are fractions, and pairs of score-preserving controls contribute their mean.
