"""Detect the first bitwise fixed point and check it with one more update."""

import numpy as np

BATCH = 16
LIMIT = 5120
MAX_LIMIT = 131072


def _identical(x, y):
    import mlx.core as mx

    if x.dtype != mx.float32 or y.dtype != mx.float32 or x.shape != y.shape:
        raise ValueError("Unexpected recurrent state layout")
    return (x.view(mx.uint32) == y.view(mx.uint32)).all((1, 2, 3))


def _trace(model, givens, step, h, h_next):
    import mlx.core as mx

    scores = np.asarray(model.scores(h_next)[0])
    top = np.sort(scores, axis=-1)
    digits = np.where(givens, givens, scores.argmax(-1) + 1)
    return {
        "pass": step,
        "grid": "".join(map(str, digits)),
        "rms": mx.sqrt(mx.mean((h_next[0] - h[0]) ** 2)).item(),
        "margins": (top[:, -1] - top[:, -2]).tolist(),
    }


def _batch(model, grids, limit, trace):
    import mlx.core as mx

    # Padding preserves the tensor shape used to evaluate the released models.
    n = len(grids)
    x = mx.array(grids[np.resize(np.arange(n), BATCH)], mx.int32)
    h, context, state = model.start(x)
    mx.eval(h, context, state)
    steps = np.zeros(n, np.int32)
    frames = []
    for offset in range(0, limit + 1, 32):
        hits = []
        finite = mx.isfinite(h).all() & mx.isfinite(state).all()
        for j in range(min(32, limit + 1 - offset)):
            step = offset + j + 1
            h_next, state_next = model.advance(h, context, state)
            hits.append(_identical(h, h_next) & _identical(state, state_next))
            finite = finite & mx.isfinite(h_next).all() & mx.isfinite(state_next).all()
            if step <= trace and not steps[0]:
                frames.append(_trace(model, grids[0], step, h, h_next))
            if step <= limit:
                terminal = h_next
            h, state = h_next, state_next
            # Bound the lazy compute graph, including for the 192-channel model.
            if j % 2:
                mx.eval(h, state, hits[-2:], finite)

        repeat = np.asarray(mx.stack(hits, axis=1))[:n]
        if not finite.item():
            raise FloatingPointError("Nonfinite recurrent state")
        if (repeat[:, :-1] & ~repeat[:, 1:]).any() or not repeat[steps > 0, 0].all():
            raise RuntimeError("Recurrent state moved after an exact repeat")
        first = offset + 1 + repeat.argmax(1)
        new = (steps == 0) & repeat.any(1) & (first <= limit)
        steps[new] = first[new]
        if (steps > 0).all() and steps.max() < offset + len(hits):
            break

    scores = model.scores(terminal)
    if not mx.isfinite(scores).all().item():
        raise FloatingPointError("Nonfinite readout")
    digits = np.asarray(scores.argmax(-1))[:n] + 1
    last = np.where(grids != 0, grids, digits).astype(np.uint8)
    return steps, last, frames[: steps[0] or trace]


def solve(model, grids, *, limit=LIMIT, trace=0):
    """Run an N × 81 integer array. Zero indicates a blank.

    verified records exact state convergence, independent of Sudoku validity.
    Unsettled rows have zero steps and answers. last retains terminal readouts.
    trace requests the first N predictions and cosine margins for the first row.
    """
    grids = np.asarray(grids)
    if not (
        grids.ndim == 2
        and grids.shape[1] == 81
        and len(grids)
        and grids.dtype.kind in "iu"
        and grids.min() >= 0
        and grids.max() <= 9
        and isinstance(limit, int)
        and 1 <= limit <= MAX_LIMIT
        and isinstance(trace, int)
        and 0 <= trace <= min(limit, LIMIT)
    ):
        raise ValueError("Invalid grids, limit or trace length")

    steps = np.empty(len(grids), np.int32)
    last = np.empty(grids.shape, np.uint8)
    for i in range(0, len(grids), BATCH):
        rows = slice(i, i + BATCH)
        steps[rows], last[rows], frames = _batch(
            model, grids[rows], limit, trace if i == 0 else 0
        )
        if i == 0:
            first_trace = frames
    verified = steps > 0
    return {
        "answer": np.where(verified[:, None], last, 0),
        "steps": steps,
        "verified": verified,
        "last": last,
        "trace": first_trace,
    }
