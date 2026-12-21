# Dual readout protocol

Fixed locally before running the new panels. This is a lab record, without an external registry.

## Scope

Run original frozen 61,152-parameter variable-depth students in order 17, 29, 41, 53, 71. Each run gets only the 29 givens. No modifications or memory. Take 512 uninterrupted updates. At each pass predict six grids in parallel from that single recurrent state. No previous states, time, future states, answer lists, Sudoku rules, clue masks or observer feedback enter any readout. The usual score winner produces A. A forecast is a single 81-digit grid, with no validity filtering or selection across readers.

The new general and difficult panels each have 128 families of four inputs with 1, 2, 3 or 4 solutions. The difficult panel stalls under singles. Use all 1,024 inputs for each seed. Keep whole families and all five seeds together when resampling. Use development panels only for fitting. The student never trains here.

## Development

Use 864 inputs from four earlier panels per seed. Fit on natural switches by that seed. Each switch supplies the first and last states showing A before B and the student's own eventual B. Include both even if coincident. Seed 17 development data informed the design, including a pilot split and a sweep over linear penalties and weights. No evaluation panel is used for model selection.

* Primary **pair** diagnostic. Shared logistic function of the two leading 48-dimensional slot vectors, predicting whether that cell changes. Emit the runner-up above threshold and the ordinary winner otherwise. Ridge 0.0001, changed cells weighted fourfold. One global threshold per seed, chosen to maximize exact boards on development snapshots.
* **Linear** diagnostic. A single shared 48-vector on every digit slot with unconstrained nine-way argmax, fit by ridge softmax with the same penalty and weights. No sorting or ordinary winner input.
* **Scores** control. Same logistic calibration as pair using only the two highest scores, their ratio, quadratic features and total sum of squared scores.
* **Ratio** control. Calibrate only the runner-up to winner ratio. **Fixed** uses 0.2 for every seed, without fitting. This threshold was informed by prior exploration.
* **Scrambled** control. Fit pair with change labels shuffled within each board. Set threshold to match aggregate development change prevalence, as randomly scattered change labels cannot reliably calibrate on whole boards.

## Endpoints

Primary event per input and seed. First valid A no later than pass 128. B is the first distinct valid output in the next 128 passes, allowing invalid intermediates. At the instant of first A, count exact B, any other distinct valid solution, repeats of A and invalid forecasts. Include all cells including givens. Report the no-switch and unique-sibling controls separately, plus counts over all ambiguous runs. Break out 3–4-answer cases, sizes of A–B differences, and results leaving out seed 29. Compare pair to score controls with stratified bootstrap intervals over families, conditional on these five students.

Secondary timing. Read at 1, 4, 8 and 16 updates before the first departure from A, requiring an uninterrupted A from first arrival through the selected frame up to departure. Also read at last A before B, possibly after invalid frames. These are retrospective endpoints. Characterize uninterrupted runs of joint exact decodes. Never count a later successful frame as a first-frame hit.

Secondary destination test. Compare the same puzzle showing the same A with different next valid boards. Across seeds, compare all pairs of qualifying first switches. Within a seed, follow all 512 steps, collapsing consecutive equal valid grids in the valid subsequence. Use the first chronologically resolved pair of visits with the same A and different successors per puzzle and seed. Compare first and last A for both visits, own vs exchanged targets, and both forecasts exactly right. For a coordination control, randomly exchange corresponding forecast digits independently between the two visits. These dependent comparisons are descriptive. No success in any timing test by itself establishes two separately stored objects or an internal search algorithm.
