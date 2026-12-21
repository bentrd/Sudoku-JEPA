# Evaluation protocol

Each model runs on the same 10,000 boards with seeds 17, 29, 41, 53 and 71. Each model–seed pair is evaluated independently. There is no voting or retry with a different seed. The common pass limit is 5,120.

| Seed | Tiny correct | Tiny timeout | Tiny wrong | Base correct | Base timeout | Base wrong | Large correct | Large timeout | Large wrong |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 17 | 9,802 | 198 | 0 | 9,998 | 2 | 0 | 9,999 | 1 | 0 |
| 29 | 9,949 | 51 | 0 | 9,989 | 11 | 0 | 9,993 | 7 | 0 |
| 41 | 9,566 | 434 | 0 | 9,994 | 6 | 0 | 9,997 | 3 | 0 |
| 53 | 9,999 | 1 | 0 | 9,890 | 110 | 0 | 9,995 | 5 | 0 |
| 71 | 9,953 | 47 | 0 | 9,983 | 14 | 3 | 10,000 | 0 | 0 |

All five seeds solved the same 9,370 puzzles for Tiny, 9,862 for Base and 9,985 for Large. The 50,000 puzzle–seed pairs for each model share puzzles and weights.

## Puzzles

[puzzles.csv](puzzles.csv) stores an ID, the givens in row order (zero for a blank), the unique solution, clue count, reference branch count and cohort. Read the grid columns as strings.

- 7,500 puzzles have 36, 30 or 26 clues, 2,500 at each level.
- The other 2,500 come from 50,000 puzzles with no further removable clue under uniqueness. They resisted singles and locked candidates. The hardest 500 form the extreme cohort.
- Difficulty is specific to the generator. The reference uniqueness proof exhausts singles and branches on a cell with the fewest options. Its branch count depends on search order.
- A separate exact-cover solver verified uniqueness. Puzzles were deduplicated against known training families under digit permutations, structural row and column permutations, and transposition.

## Scoring

The model sees only the givens. An exact repeat requires bitwise equality of the hidden tensor, feedback memory, previous hidden tensor and accumulated motion in float32. A further update confirms equality. The first repeat must occur by pass 5,120. Scores use the decoded grid with givens restored and compare all 81 digits with the independent solution.

[results.csv](results.csv) uses the same IDs. Columns identify the model and seed. A positive integer is the first repeat pass for a correct solution, zero denotes a timeout, and a negative integer is minus the pass of an incorrect fixed point. Base seed 71 returned three incorrect fixed points on puzzles 7983, 8436 and 8622.

The reference runs used MLX 0.33.0 and batches of 16. Tiny and Base used a 256-pass screen. Pending grids were recomputed from their original inputs with the same weights and tensor shape. Large retained active states and filled vacant slots every 16 passes. Floating-point reduction order can change trajectories on other runtimes.

## Large at longer pass limits

The [ten challenges](challenges.csv) form a separate stress test. They include [Philip Newman’s Loki](https://github.com/denis-berthier/CSP-Rules-Examples/blob/main/Sudoku-a/Tridagons/Loki-11.9.clp), three puzzles selected for search depth and one B13B puzzle from the [Monhard collection](https://github.com/denis-berthier/Sudoku-classif/tree/15c9d217b08d2d3ebf0f147d4f7c0beb5c2fcdb2/Monhard-until-2023-08-15-TE23), and [five published grids](https://www.suuudokuuu.com/hardest-sudoku-puzzles) from AI Escargot through Everest. The ten grids have unique solutions and distinct solution families outside the benchmark.

| Seed | Benchmark at 32,768 | Benchmark at 131,072 | Challenges at 5,120 | Challenges at 32,768 | Challenges at 131,072 |
|---:|---:|---:|---:|---:|---:|
| 17 | 10,000 | 10,000 | 8 | 10 | 10 |
| 29 | 9,999 | 9,999 | 6 | 9 | 10 |
| 41 | 10,000 | 10,000 | 8 | 9 | 10 |
| 53 | 9,998 | 10,000 | 7 | 7 | 8 |
| 71 | 10,000 | 10,000 | 8 | 10 | 10 |

[large-extended.csv](large-extended.csv) gives the final pass counts for the 15 benchmark grids where at least one seed timed out at 5,120. All other rows are unchanged. Both this file and [challenges.csv](challenges.csv) use the signed format above through pass 131,072. At that limit, seed 29 timed out on benchmark grid 3349 and seed 53 timed out on TE2-486 and TE2-11. All other Large runs converged correctly.

The first two limits observe the same trajectory. After inspecting the results at 32,768, we extended the eight unsettled runs by restoring their full float32 states in batches of 16. The continuation used the same coefficients and no restarts.

Both panels were reused during development and excluded from training. Tiny’s feedback was refitted on training masks after observing failures. For each Large seed, we compared 12 predefined feedback settings using masked teacher prediction error on 24 calibration puzzles. Twelve were generated and twelve came from Monhard. Calibration excluded benchmark and challenge families by symmetry.
