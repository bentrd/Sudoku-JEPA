"""Reproduce the external readouts using four development panels only."""

import argparse

import mlx.core as mx
import numpy as np
from replay import BATCH, HERE, SEEDS, inputs, load_student, step_for

from sudoku_jepa.guarded import guarded

DEVELOPMENT = ("dev-replication", "dev-challenge", "old-main", "old-difficult")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def initial(model, grids):
    h = model.encoder(mx.array(grids, mx.int32))
    drive = 0.35 * model.drive(h)
    mx.eval(h, drive)
    return h, drive


def rollout(step, state, drive, length):
    frames, finite = [], []
    for i in range(length):
        state, _, pred, ok = step(state, drive)
        frames.append(pred)
        finite.append(ok)
        if i % 8 == 7:
            mx.eval(state, frames[-8:], finite[-8:])
    check(bool(mx.stack(finite).all().item()), "Non-finite trajectory")
    return np.asarray(mx.stack(frames, 1)).copy()


def all_valid(grids, digits):
    x = digits.reshape(-1, 9, 9)
    boxes = x.reshape(-1, 3, 3, 3, 3).transpose(0, 1, 3, 2, 4).reshape(-1, 9, 9)
    ok = np.ones(len(x), bool)
    for units in (x, x.swapaxes(1, 2), boxes):
        ok &= (np.sort(units, axis=-1) == np.arange(1, 10)).all((1, 2))
    match = ((digits == grids[:, None]) | (grids[:, None] == 0)).all(-1)
    return ok.reshape(match.shape) & match


def capture_dev(model, step, grids):
    """Use only the model's own earlier trajectories to label the external probe."""
    h, drive = initial(model, grids)
    raw = rollout(step, h, drive, 256)
    ok = all_valid(grids, raw)
    ids = []
    for i, row in enumerate(ok):
        valid = np.flatnonzero(row)
        if len(valid) == 0 or valid[0] >= 128:
            continue
        a = int(valid[0])
        b = next(
            (int(t) for t in valid if t <= a + 128 and (raw[i, t] != raw[i, a]).any()),
            None,
        )
        if b is None:
            continue
        last = int(np.flatnonzero((raw[i, :b] == raw[i, a]).all(1))[-1])
        ids.append((i, a, last, b))
    ix = np.asarray(ids, dtype=int).reshape(-1, 4)
    shape = (len(ix), 2, 81, 9)
    states = np.empty((*shape, 48), np.float32)
    energy = np.empty(shape, np.float32)
    if len(ix):
        preds = []
        for t in range(int(ix[:, 2].max()) + 1):
            h, e, p, _ = step(h, drive)
            preds.append(p)
            a, b = np.where(ix[:, 1:3] == t)
            if len(a):
                states[a, b] = np.asarray(h)[ix[a, 0]]
                energy[a, b] = np.asarray(e)[ix[a, 0]]
            if t % 8 == 7:
                mx.eval(h, preds[-8:])
        check(
            np.array_equal(raw[:, : len(preds)], np.asarray(mx.stack(preds, 1))),
            "Dev restart diverged",
        )
    return raw, ix, states, energy


def logistic(x, y, mass, ridge, steps=14):
    """Small ridge softmax. Reduce sufficient statistics in bounded chunks."""
    width = x.shape[-1]
    theta = np.zeros(width)
    reg = ridge * mass.sum()
    for _ in range(steps):
        g = reg * theta
        hess = reg * np.eye(width)
        for start in range(0, len(x), 2048):
            stop = start + 2048
            f = x[start:stop].astype(float)
            target = y[start:stop]
            m = mass[start:stop, None]
            logits = f @ theta
            p = np.exp(logits - logits.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            mu = (p[:, None, :] @ f)[:, 0]
            g += ((mu - f[np.arange(len(f)), target]) * m).sum(0)
            flat = f.reshape(-1, width)
            hess += flat.T @ (flat * (m * p).reshape(-1, 1)) - mu.T @ (mu * m)
        delta = np.linalg.solve(hess, g)
        length = np.linalg.norm(delta)
        theta -= delta * min(1.0, 4 / max(length, 1e-8))
        if length < 1e-6:
            break
    check(np.isfinite(theta).all(), "Bad readout")
    return theta.astype(np.float32)


def top(h, q):
    a = q.argmax(-1)
    idx = np.indices(a.shape)
    ix = (*idx, a)
    u = q[ix]
    r = q.copy()
    r[ix] = -1
    b = r.argmax(-1)
    iy = (*idx, b)
    v = q[iy]
    ratio = v / u
    scores = np.stack(
        (u, v, ratio, u * u, v * v, u * v, (q * q).sum(-1), np.ones_like(v)), axis=-1
    )
    pair = np.concatenate([h[ix], h[iy], np.ones((*a.shape, 1), np.float32)], axis=-1)
    return a, b, ratio, pair, scores


def threshold(a, b, y, score):
    """Find one shared threshold on development boards. No test-time search."""
    lo = np.where(a == y, score, -np.inf).max(-1)
    hi = np.where(b == y, score, np.inf).min(-1)
    ok = ((a == y) | (b == y)).all(-1) & (hi > lo) & np.isfinite(hi) & np.isfinite(lo)
    check(ok.any(), "No separable development examples")
    cuts = np.unique(np.r_[lo[ok], hi[ok]])
    center = (cuts[:-1] + cuts[1:]) * 0.5
    counts = ((center > lo[ok, None]) & (center <= hi[ok, None])).sum(0)
    return center[np.argmax(counts)]


def binary(features, change):
    f = features.reshape(-1, features.shape[-1])
    y = change.flatten().astype(int)
    return logistic(
        np.stack([np.zeros_like(f), f], axis=1), y, np.where(y, 4.0, 1.0), 1e-4
    )


def fit(data, weight=4, ridge=1e-4):
    h, q, y = data
    a, b, ratio, pair, scores = top(h, q)
    change = a != y
    w = logistic(
        h.reshape(-1, 9, 48),
        y.flatten(),
        np.where(change, weight, 1.0).flatten(),
        ridge,
    )
    v = binary(pair, change)
    r = binary(scores, change)
    # Keep the distribution of changes on each board, destroy their location.
    perm = np.random.default_rng(3494).permuted(change, axis=-1)
    sham = binary(pair, perm)
    return {
        "linear": w,
        "pair": v,
        "scores": r,
        "sham": sham,
        "pair_cut": threshold(a, b, y, pair @ v),
        "ratio_cut": threshold(a, b, y, ratio),
        "score_cut": threshold(a, b, y, scores @ r),
        "sham_cut": np.float32(np.quantile(pair @ sham, 1 - change.mean())),
    }


def refit(seed):
    student = load_student(seed)
    step = step_for(student)
    rows = []
    for panel in DEVELOPMENT:
        x = inputs(panel)
        for start in range(0, len(x), BATCH):
            raw, ix, h, q = capture_dev(student, step, x[start : start + BATCH])
            i, _, _, b = ix.T
            rows.append((h, q, np.repeat(raw[i, b, None], 2, axis=1) - 1))
    data = tuple(np.concatenate(parts) for parts in zip(*rows, strict=True))
    del rows
    fitted = fit(data)
    with np.load(HERE / f"weights/{seed}.npz") as reference:
        check(set(reference.files) == set(fitted), "Reader mismatch")
        for key, value in fitted.items():
            np.testing.assert_allclose(
                value, reference[key], atol=1e-6, rtol=1e-6, err_msg=key
            )
    print(
        f"Seed {seed} · {len(data[0])} development switches · coefficients matched",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    for seed in SEEDS if args.seed is None else (args.seed,):
        refit(seed)
        mx.clear_cache()


if __name__ == "__main__":
    guarded(main)
