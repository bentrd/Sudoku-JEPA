# Development studies

These are exploratory comparisons from the development of Sudoku-JEPA. Some panels were reused to refine the models. Compare conditions within each experiment. The [release benchmark](../../benchmark/README.md) scores all three published solvers on the same 10,000 uniquely solvable puzzles.

The tables below summarize archived runs. The CSVs give aggregate counts, separated by seed when available. They omit the original training sets and individual development puzzles. Five-seed totals count five evaluations of each puzzle, with seeds 17, 29, 41, 53 and 71.

## What did the fitted memory recover?

The [Base checkpoints](../../checkpoints/base) contain a spatial matrix estimated from the teacher’s embeddings of complete grids. For each seed, we averaged the 81 × 81 matrix of inner products between cell embeddings over 256 training families. We projected onto the directions with eigenvalues below 0.0001 times the largest eigenvalue. This fitting step used no explicit list of Sudoku units. The encoder already pools over rows, columns and boxes.

We compared the result with a geometric reference after fitting. Form an 81 × 27 matrix of row, column and box membership indicators, center each column and project onto their span. **All five fitted matrices matched this rank-20 projector to within 0.0001 relative Frobenius error.** Each seed’s nine fitted prototypes also matched nine distinct digit templates with cosine similarity above 0.995.

Does the spatial term matter? We zeroed only this matrix, keeping the recall settings fixed. On a development panel of 300 unique-solution puzzles, every run still reached an exact float32 fixed point. Correct solutions fell from **1,500 to 245** across five seeds. Retuning after removal could change that result. [Geometry and ablation by seed](spatial.csv)

## What changed when we varied training depth?

We compared 61,152-parameter students on 2,048 held-out puzzles. Both schedules used 4,096 updates with matched training views. One used five recurrent passes per update. The other shuffled the depths 2, 2, 3, 3, 4, 5, 5 and 16 every eight updates. Each schedule applied the recurrent block 20,480 times. At evaluation the clues stayed fixed and we decoded all blanks together.

| Seed | Training depth | Correct at pass 12 | Pass 32 | Pass 128 |
|---:|---|---:|---:|---:|
| 17 | Five | 1,452 | 0 | 0 |
| 17 | Variable | 1,752 | 2,002 | 2,031 |
| 29 | Five | 450 | 4 | 3 |
| 29 | Variable | 1,711 | 1,969 | 1,833 |

Variable depth improved performance beyond the training horizon. More inference steps could still hurt, as seed 29 shows. [Depth sweep](depth.csv)

**Teacher controls.** At five passes on seed 17, the moving-average teacher yielded 91.95% correct blanks. A frozen, randomly initialized teacher yielded 91.88%. Pairing puzzles with unrelated targets reduced accuracy to 10.60%, even though prediction–target cosine similarity reached 0.998. The same similarity held for unrelated examples. High alignment alone can mask collapse. [Target controls](targets.csv)

## When should the recurrence stop?

* **Small updates.** Five variable-depth students each received 512 additional training updates with or without a penalty on movement near the teacher target. Stopping after three small hidden-state changes, or at 64 passes, took 23.03 passes on average without the penalty and 21.69 with it. Correct grids totaled 50,849 and 50,836 respectively on 10,240 puzzles per seed. A separate cutoff calibrated on seed 17 shortened the penalized runs to 14.91 passes but gave 31 wrong early exits. [Stopping rules](stopping.csv)
* **Exact equality.** On 512 puzzles per seed, the penalized students had 2,545 correct grids at pass 256 and zero exact state repeats between successive passes. Replacing the update with the elementwise maximum of the old state and its proposal made every state settle by 256, but only 237 grids were right. After 1,024 further training updates, all 2,560 runs settled by pass 4,096 and 2,251 were right. [Pooling comparison](pooling.csv)
* **Feedback and recall.** On the 300-puzzle panel used for the spatial ablation, extending the control from 640 to 5,120 steps raised correct runs from 1,478 to 1,485. A grid qualified when every blank’s winning template cosine reached 0.93. A run counted if the correct grid qualified and no other grid did. Fitted feedback raised the count to 1,498, and requiring eight consecutive identical qualifying grids gave 1,500. None of those feedback trajectories reached exact state equality. Adding fitted recall yielded 1,500 correct fixed points by pass 821, without the streak rule. The panel informed design choices. [Pass budgets and readouts](development-panel.csv)

## Did a named technique emerge?

After training, we used matched clue changes to test the penalized and retrained pooled models. These diagnostic inputs can admit multiple completions. At pass four we measured a target digit’s template cosine relative to other locally legal digits. A positive shift means the model gave the digit more support after the pattern broke.

**Pointing.** A box can confine a digit to one line, excluding it elsewhere on that line. We selected 299 pairs where breaking the pattern made the target digit feasible, with local candidates unchanged and singles stalled. The shift had the expected sign in 1,462/1,495 pooled runs, 1,428 unpooled runs and 776 untrained controls.

**Y-Wing.** The pooled model shifted in the expected direction on 467/525 runs across 105 matched pairs. Yet the mean wing effect was almost identical when an extra deletion preserved the pivot or disabled the deduction (+0.342 versus +0.339). The response could reflect local feasibility. Neither experiment identifies a specific solving algorithm. [Score shifts and controls](techniques.csv)

## Can an intervention redirect the answer?

On 160 constructed pairs with opposite forced target digits, copying the pivot cell’s encoded features and corresponding input drive made the pooled model choose both correct target digits in 799/800 paired runs at equality. Copying another blank’s features gave 35/800. This shows influence in a designed geometry where simpler copying strategies are also possible.

A separate test deliberately removed clues to leave **exactly two solutions** on each of 192 puzzles. After 12 passes, an external procedure selected the least certain blank and mapped the contrast between its top two digit templates back through the projection. Two copies of the original encoded state received opposite changes of magnitude 8 to the strongest coordinate. This was a large intervention. Each copy then ran for 32 passes with the original input drive.

The unpooled students produced both complete solutions in 373/960 paired runs. The same change at a random coordinate of that cell gave 49/960. Spreading the same norm across the contrast vector gave 654/960. The experimenter supplied the two branches. [Target reversals and two-grid recovery](steering.csv)

## Could the solver help construct puzzles?

Starting from a noisy empty board, direct recurrence generated zero valid grids in 160 trials. Starting with three shuffled diagonal boxes gave 36/160, including 31 from one seed. An external procedure that repeatedly committed the most confident digit and restarted from the updated grid gave 21/160 and 160/160 respectively under a different compute budget.

For 60 verified unique 32-clue puzzles, we tried all 16 mirrored clue-pair removals. Ranking by earliest fixed point within 128 passes preserved uniqueness on 49 first choices. Across all candidates, 307/960 removals preserved uniqueness. A separate solver checked each candidate. Fast settling can help rank deletions but cannot certify uniqueness. [Generation and clue selection](generation.csv)

## Earlier supervised baselines

These seed-17 experiments trained move predictors with action supervision. A verified solve required both a correct final board and an independent justification of every move.

* A move head on a frozen digit-supervised encoder completed 242/1,024 puzzles, with 82 verified solves. A move head on the early JEPA encoder had none.
* On another 1,280 puzzles, 97 stalled under singles. A single shared head verified 10 of those 97. Nineteen heads verified 14 without technique labels and 24 with them.
* On a separate 2,048-puzzle panel, increasing the supervised policy from 5,219 to 1,000,169 parameters raised verified solves from 1,911 to 1,915. The 99,619-parameter model reached 1,916. On that same panel, carrying a recurrent policy’s memory between moves gave one additional verified solve over resetting it.

These comparisons concern action prediction. The published solvers train on masked embeddings and use a different inference procedure. [Supervised policy results](policies.csv)
