# Evaluation protocol

Each model runs on the same 10,000 boards with seeds 17, 29, 41, 53 and 71. Each model–seed pair is evaluated independently. There is no voting or retry with a different seed.

| Seed | Tiny correct | Tiny timeout | Tiny wrong | Base correct | Base timeout | Base wrong |
|---:|---:|---:|---:|---:|---:|---:|
| 17 | 9,802 | 198 | 0 | 9,998 | 2 | 0 |
| 29 | 9,949 | 51 | 0 | 9,989 | 11 | 0 |
| 41 | 9,566 | 434 | 0 | 9,994 | 6 | 0 |
| 53 | 9,999 | 1 | 0 | 9,890 | 110 | 0 |
| 71 | 9,953 | 47 | 0 | 9,983 | 14 | 3 |

All five seeds solved the same 9,370 puzzles for Tiny and 9,862 for Base. Score variation across seeds is substantial. The 50,000 puzzle–seed pairs share puzzles and weights.

## Puzzles

[puzzles.csv](puzzles.csv) stores an ID, the givens in row order (zero for a blank), the unique solution, clue count, reference branch count and cohort. Read the grid columns as strings.

- 7,500 puzzles have 36, 30 or 26 clues, 2,500 at each level.
- The other 2,500 come from 50,000 puzzles with no further removable clue under uniqueness. They resisted singles and locked candidates. The hardest 500 form the extreme cohort.
- Difficulty is specific to the generator. The reference uniqueness proof exhausts singles and branches on a cell with the fewest options. Its branch count depends on search order.
- A separate exact-cover solver verified uniqueness. Puzzles were deduplicated against known training families under digit permutations, structural row and column permutations, and transposition.

## Scoring

The model sees only the givens. An exact repeat requires bitwise equality of the hidden tensor, feedback memory, previous hidden tensor and accumulated motion in float32. A further update confirms equality. The first repeat must occur by pass 5,120. Scores use the decoded grid with givens restored and compare all 81 digits with the independent solution.

[results.csv](results.csv) uses the same IDs. Columns identify the model and seed. A positive integer is the first repeat pass for a correct solution, zero denotes a timeout, and a negative integer is minus the pass of an incorrect fixed point. Base seed 71 returned three incorrect fixed points on puzzles 7983, 8436 and 8622.

The reference run used MLX 0.33.0, batches of 16 and a 256-pass screen. Pending grids were recomputed from their original inputs with the same weights and tensor shape. The screen only saves computation. Floating-point reduction order can change later trajectories on other runtimes.

The puzzles were excluded from training. The evaluation panel was reused while developing Tiny, including a feedback refit after observing failures. The numerical fit used training data only.
