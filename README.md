# Sudoku-JEPA

[Run in the browser](https://bentrd.github.io/Sudoku-JEPA/) · [Benchmark](benchmark/) · [Research](research/) · [Download checkpoints](https://github.com/bentrd/Sudoku-JEPA/releases/tag/v0.2.0)

A recurrent joint-embedding predictive architecture for 9 × 9 Sudoku. Given a partially filled board, the model learns to predict a representation of the complete grid. Each pass updates all cells together. The solver uses no search routine, technique labels or digit classification loss.

## Solving uniquely determined puzzles

We evaluated each model on the same 10,000 uniquely solvable puzzles with five training seeds. A run counts as correct if it reaches an exact fixed point within **5,120 passes** and matches the solution.

| Model | Trainable core | Stored values | Correct / 50,000 | Accuracy | Timeouts | Wrong fixed points |
|:---|---:|---:|---:|---:|---:|---:|
| [Tiny](checkpoints/tiny) | 7,072 | 9,684 | 49,269 | 98.538% | 731 | 0 |
| [Base](checkpoints/base) | 61,152 | 79,388 | 49,854 | 99.708% | 143 | 3 |
| [Large](checkpoints/large) | 963,456 | 994,580 | 49,984 | 99.968% | 16 | 0 |

Stored values include all float32 model weights, fitted memory, feedback parameters and readout. The training teacher and working buffers are excluded. Results are from MLX. The panel was reused during model development, so these numbers are a comparison on a known benchmark.

Large seed 71 solved all 10,000 puzzles and eight of ten [additional challenges](benchmark/challenges.csv) at this limit. At 32,768 passes, seeds 17 and 71 each solved both sets in full. At 131,072 passes, seed 41 also did so. Each run followed one continuous trajectory.

[Protocol and per-seed scores](benchmark/README.md) · [Puzzles and solutions](benchmark/puzzles.csv) · [Per-run results](benchmark/results.csv)

## What happens inside the recurrence?

For a separate set of experiments we removed clues to give a puzzle several valid completions. This lets us measure whether a model visits different answers without changing its input. These deliberately ambiguous puzzles are excluded from the solving benchmark.

* **Where is the ambiguity?** At pass 16 the highest-entropy blank could take different values across solutions in [1,011 of 1,080 ambiguous runs](research/autonomy/). A uniformly chosen blank would average 34.3%.
* **What changes the next solution?** On copies of the same state, weakening four leading digit representations produced [882 switches versus 676 after reinforcing them](research/interventions/), across 2,108 paired runs. Both edits left the immediately visible digits unchanged.
* **Can one state reveal two complete grids?** A linear reader sometimes recovered the exact next solution. At a fixed time on a new panel it covered [31 of 322 switches](research/dual-readout/), with substantial differences between seeds.

The original research student and the released Base solver have the same core size but different weights and dynamics. The [research guide](research/) separates the experiments, their controls and what each can establish.

## Inference

The [browser viewer](https://bentrd.github.io/Sudoku-JEPA/) runs a single model locally using WebAssembly SIMD. [Try Large on AI Escargot](https://bentrd.github.io/Sudoku-JEPA/?model=large&puzzle=ai-escargot), choose a sample or enter your own grid. Pause, step or scrub through the recorded passes. Floating-point differences can change the trajectory and result relative to MLX.

The browser defaults to Tiny 53, Base 17 and Large 71. These seeds had the highest scores for their respective models on the benchmark above. **Advanced settings** lets you change the seed and pass limit. If a run reaches 5,120 or 32,768 passes, **Continue** raises the limit and preserves the state and replay.

For MLX on Apple silicon with Python 3.12, run from the repository root in a virtual environment. Checkpoints live outside the Python package. Use `--checkpoints PATH` to point to a different checkpoint directory.

```sh
python -m pip install .
python -m sudoku_jepa --model large --seed 71 --trace 3 \
  620431000030982004000057000061070398003000006050326700006009032010240800700800050
```

Use `tiny`, `base` or `large` and seed 17, 29, 41, 53 or 71. The CLI defaults to seed 71 for Large and 17 for Tiny and Base. Zeros or dots denote blanks. Use `--limit` to set the pass limit up to 131,072. The JSON result distinguishes exact state convergence from Sudoku validity. Omit `--trace` to return only the final result.

## Method

The encoder represents each cell–digit pair with 16 channels in Tiny, 48 in Base and 192 in Large. Three convolutional layers pool features over rows, columns, boxes, line–box intersections and the nine digits in a cell. A shared recurrent layer updates these features.

During training an exponential moving average teacher sees a complete grid. The student predicts the teacher’s normalized cell embeddings from two masked views. The objective combines masked cosine distance with a consistency term on cells missing from both views. The teacher is discarded at inference.

The predictor uses continuous feedback and a memory fitted to training embeddings. A soft gate combines the recurrent update with a reconstruction from nine prototypes and a spatial residual. Tiny shares the prototypes with the readout, ties the residual by symmetry and includes a clue agreement term. Its feedback was refitted on difficult training masks.

Each Large model starts from the matching Base student and teacher, widened to 192 channels, and trains for 256 more updates. The recurrence tracks motion in individual digit slots and across the board. A designed sinusoidal function of motion and recall error modulates the feedback and the contribution from the clues. Masked embedding error on separate calibration puzzles selects the coefficients. These differences prevent us from isolating the effect of width.

The decoded grid is an observation of the state. Digits are never fed back as moves. A fixed point can still violate Sudoku constraints.

[Model](sudoku_jepa/model.py) · [Stopping rule](sudoku_jepa/inference.py) · [Checkpoint checksums](checkpoints/SHA256SUMS)

## Reproduction

The [browser engine](engine/solver.c) uses the same float32 weights. To check the exports, run `python engine/export.py --check` with NumPy installed. Rebuild the module with `./engine/build.sh` and Emscripten 7.0.0. To serve the included build, run `python -m http.server 8000 --bind 127.0.0.1 --directory docs` and open [localhost](http://127.0.0.1:8000/).

Run `node --test --test-concurrency=1 tests/*.test.mjs` for browser model and grid checks, and `python -m unittest discover -s tests` for MLX. The browser samples span five difficulty bands and were chosen for legible run lengths. See the [benchmark protocol](benchmark/README.md) for the full evaluation.

The [research examples](research/dual-readout/#reproduction) include a NumPy check of one saved state, the original student weights and scripts to refit and replay the diagnostic readers. The repository does not include end-to-end solver training.
