"""Recurrent latent prediction over 81 cells × 9 digit slots."""

import mlx.core as mx
from mlx import nn


class HouseConv(nn.Module):
    """Pool within rows, columns, boxes, digit slots and three-cell intersections."""

    def __init__(self, width):
        super().__init__()
        self.mix = nn.Linear(6 * width, width)
        self.norm = nn.LayerNorm(width)

    def __call__(self, h):
        batch, _, _, width = h.shape
        x = h.reshape(batch, 9, 9, 9, width)
        row = x.sum(axis=2, keepdims=True) / 3
        col = x.sum(axis=1, keepdims=True) / 3
        tiled = x.reshape(batch, 3, 3, 3, 3, 9, width)
        box = tiled.sum(axis=(2, 4), keepdims=True) / 3
        across = tiled.mean(axis=4, keepdims=True)
        down = tiled.mean(axis=2, keepdims=True)
        parts = [
            x,
            (row + col) * 0.5,
            mx.abs(row - col) * 0.5,
            mx.broadcast_to(box, tiled.shape).reshape(x.shape),
            mx.broadcast_to(x.sum(axis=3, keepdims=True) / 3, x.shape),
            ((across + down) * 0.5).reshape(x.shape),
        ]
        features = mx.concatenate(parts, axis=-1).reshape(batch, 81, 9, -1)
        return self.norm(nn.gelu(self.mix(features)) + h)


class GridEncoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.stem = nn.Linear(2, width)
        self.symbols = mx.zeros((9, width))
        self.layers = [HouseConv(width) for _ in range(3)]

    def __call__(self, grid):
        present = (grid[..., None] == mx.arange(1, 10)).astype(mx.float32)
        blank = mx.broadcast_to(grid[..., None] == 0, present.shape).astype(mx.float32)
        h = self.stem(mx.stack([present, blank], axis=-1))
        h = h + present[..., None] * self.symbols
        for layer in self.layers:
            h = layer(h)
        return h


class Core(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = GridEncoder(width)
        self.drive = nn.Linear(width, width)
        self.cell = HouseConv(width)
        self.project = nn.Linear(width, width)


def center(h):
    return h - h.mean(axis=2, keepdims=True)


class Predictor:
    """A fixed input context and a recurrent state (hidden, memory, previous, motion)."""

    def __init__(
        self,
        core,
        keys,
        values,
        residual,
        feedback,
        kernel,
        *,
        modulation=None,
        motion=None,
        templates=None,
    ):
        self.core = core
        self.keys = mx.array(keys)
        self.values = mx.array(values)
        self.residual = mx.array(residual)
        self.templates = self.keys if templates is None else mx.array(templates)
        self.feedback = mx.array(feedback)
        self.scale, self.power, self.sharpness = (
            mx.array(float(k), mx.float32) for k in kernel
        )
        self.local_motion = motion is not None
        if self.local_motion:
            modulation = motion
        self.modulation = None if modulation is None else mx.array(modulation)
        # Match each release's evaluation mode. Tiny and Large use compiled steps.
        self.advance = (
            self._advance if modulation is None else mx.compile(self._advance)
        )

    def start(self, grid):
        h = self.core.encoder(grid)
        drive = self.core.drive(h) * 0.35

        def expand(weight):
            return mx.repeat(weight.reshape(1), len(grid)).reshape(-1, 1, 1, 1)

        a, b, c, d, bias, slope, rate, offset = map(expand, self.feedback)
        context = (drive, c * center(h), a, b, d, bias, slope, rate, offset)
        if self.modulation is None:
            context += (expand(self.scale), expand(self.power))
        else:
            observed = self.keys[mx.maximum(grid - 1, 0)] * (grid != 0)[..., None]
            context += (*map(expand, self.modulation), observed)
        state = mx.concatenate(
            [mx.zeros_like(h), h, mx.zeros_like(h[..., :1])], axis=-1
        )
        return h, context, state

    def embed(self, h):
        z = self.core.project(h)
        z = z * mx.rsqrt(mx.sum(z * z, axis=(-1, -2), keepdims=True) + 1e-8)
        return z.reshape(len(h), 81, -1)

    def scores(self, h):
        """Observation only. Digit predictions never feed the next pass."""
        return self.embed(h) @ self.templates.T

    def _advance(self, h, context, state):
        drive, initial, a, b, d, bias, slope, rate, offset, *extra = context
        width = h.shape[-1]
        memory, previous, total = mx.split(state, [width, 2 * width], axis=-1)

        # Recall a clean hidden representation when the projected cells agree
        # with the prototypes and their learned spatial correlations.
        z = self.embed(h)
        attention = mx.softmax(self.sharpness * (z @ self.keys.T), axis=-1)
        clean = attention @ self.keys
        local = ((z - clean) ** 2).sum(-1).max(-1)
        spatial = ((self.residual @ clean) ** 2).sum((1, 2))
        if self.modulation is None:
            scale, power = extra
            error = ((local + spatial) * 0.5)[:, None, None, None]
            gain = mx.sigmoid(power * (mx.log(scale) - mx.log(error + 1e-8)))
        else:
            frequency, amplitude, drive_amplitude, observed = extra
            drift = (((clean - observed) ** 2).sum(-1) * (observed**2).sum(-1)).max(-1)
            error = (local + spatial + drift) * 0.5
            gain = mx.sigmoid(self.power * (mx.log(self.scale) - mx.log(error + 1e-8)))[
                :, None, None, None
            ]
        # Large integrates each slot's movement and the shared recall error.
        # The other predictors integrate only the whole-board change.
        if self.local_motion:
            variation = mx.mean((h - previous) ** 2, axis=-1, keepdims=True)
            change = variation.mean((1, 2), keepdims=True)
            total = total + rate * (
                0.5 * mx.log1p(1000 * change)
                + 0.5 * mx.log1p(1000 * variation)
                + 0.25 * mx.log1p(error)[:, None, None, None]
            )
            activity = total.mean((1, 2), keepdims=True)
        else:
            change = mx.mean((h - previous) ** 2, axis=(1, 2, 3), keepdims=True)
            total = total + rate * mx.log1p(1000 * change)
            activity = total
        engage = mx.sigmoid(offset + activity)
        strength = 2 * mx.sigmoid(bias + slope * (mx.log(change + 1e-12) + 6))
        signal = center(h)
        memory = mx.tanh(engage * (a * signal + initial) + b * memory)
        if self.modulation is not None:
            wave = mx.sin(frequency * total)
            if self.local_motion:
                wave = 0.5 * mx.sin(frequency * activity) + 0.5 * wave
            wave = engage * wave
            drive = drive * (1 + drive_amplitude * wave)
            strength = strength * (1 + amplitude * wave)
        proposal = self.core.cell(h + drive + strength * (engage * d * signal + memory))

        keep = 1 - gain
        target = (attention @ self.values).reshape(h.shape)
        next_state = mx.concatenate([keep * memory, h, keep * total], axis=-1)
        return keep * proposal + gain * target, next_state
