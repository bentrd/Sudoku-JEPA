# Sudoku-JEPA

[Run in the browser](https://bentrd.github.io/Sudoku-JEPA/) · [Download checkpoints](https://github.com/bentrd/Sudoku-JEPA/releases/tag/v0.1.0)

A recurrent joint-embedding predictive architecture for 9 × 9 Sudoku. The model updates a continuous representation of the whole board. Each pass can revise any blank cell. No search routine, technique labels or digit classification loss are used.

## Results

The same 10,000 uniquely solvable puzzles were evaluated separately with five training seeds per model. The score is the fraction of runs that reached an exact fixed point **and** matched the solution.

| Model | Trainable core | Stored values | Correct / 50,000 | Accuracy | Timeouts | Wrong fixed points |
|:---|---:|---:|---:|---:|---:|---:|
| [Tiny](checkpoints/tiny) | 7,072 | 9,684 | 49,269 | 98.538% | 731 | 0 |
| [Base](checkpoints/base) | 61,152 | 79,388 | 49,854 | 99.708% | 143 | 3 |

Stored values include all float32 model weights, fitted memory, feedback parameters and readout. The training teacher and working buffers are excluded. Results are from MLX. The panel was reused during model development, so these numbers are a comparison on a known benchmark.

[Protocol and per-seed scores](benchmark/README.md) · [Puzzles and solutions](benchmark/puzzles.csv) · [Per-run results](benchmark/results.csv)

## Inference

The [browser viewer](https://bentrd.github.io/Sudoku-JEPA/) runs a single model locally using WebAssembly SIMD. Choose a sample or enter a puzzle, then run at a selected rate or full speed. Pause, step or scrub through the recorded passes. Floating-point differences can change the trajectory and result relative to MLX.

Selecting Tiny loads seed 53 and selecting Base loads seed 17. These defaults had the highest scores for each model on the benchmark above. **Advanced settings** lets you try any of the five training seeds.

For MLX on Apple silicon with Python 3.12, run from the repository root in a virtual environment. Checkpoints live outside the Python package. Use `--checkpoints PATH` to point to a different checkpoint directory.

```sh
python -m pip install .
python -m sudoku_jepa --model base --seed 17 --trace 3 \
  620431000030982004000057000061070398003000006050326700006009032010240800700800050
```

Use `tiny` or `base` and seed 17, 29, 41, 53 or 71. Zeros or dots denote blanks. The JSON result distinguishes exact state convergence from Sudoku validity. Omit `--trace` to return only the final result.

## Method

The encoder represents each cell–digit pair with 16 channels in Tiny and 48 in Base. Three convolutional layers pool features over rows, columns, boxes, line–box intersections and the nine digits in a cell. A shared recurrent layer updates these features.

During training an exponential moving average teacher sees a complete grid. The student predicts the teacher’s normalized cell embeddings from two masked views. The objective combines masked cosine distance with a consistency term on cells missing from both views. The teacher is discarded at inference.

The predictor uses continuous feedback and a memory fitted to training embeddings. A soft gate combines the recurrent update with a reconstruction from nine prototypes and a spatial residual. Tiny shares the prototypes with the readout, ties the residual by symmetry and includes a clue agreement term. Its feedback was refitted on difficult training masks. These design differences make this a comparison of two systems. The effect of width alone remains unmeasured.

The decoded grid is an observation of the state. Digits are never fed back as moves. A fixed point can still violate Sudoku constraints.

[Model](sudoku_jepa/model.py) · [Stopping rule](sudoku_jepa/inference.py) · [Checkpoint checksums](checkpoints/SHA256SUMS)

## Reproduction

The [browser engine](engine/solver.c) uses the same float32 weights. To check the exports, run `python engine/export.py --check` with NumPy installed. Rebuild the module with `./engine/build.sh` and Emscripten 7.0.0. To serve the included build, run `python -m http.server 8000 --bind 127.0.0.1 --directory docs` and open [localhost](http://127.0.0.1:8000/).

Run `node --test tests/*.test.mjs` for browser model and grid checks, and `python -m unittest discover -s tests` for MLX. The browser samples span five difficulty bands and were chosen for legible run lengths. See the [benchmark protocol](benchmark/README.md) for the full evaluation.

This release contains inference code, checkpoints and evaluation data. Training code is outside its scope.
