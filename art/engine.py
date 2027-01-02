"""Colours, matrices and timing, shared by the films and the buttons."""

import numpy as np

# Two themes, one drawing: every tone is a step from the page towards the ink. The accent is the yellow
# of Mumbai's black-and-yellow taxis, and each scene gets to use it once.
THEMES = {"dark": ("#0d1117", "#ffffff", "#f7c325"), "light": ("#ffffff", "#0d1117", "#f2b100")}
UNIT = 2  # drawing units per layout pixel, so that whole numbers are precise enough
NIGHT = "#0d1117"


def _rgb(c):
    return np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float)


def mix(a, b, t):
    t = min(1.0, max(0.0, t))
    return "#" + "".join(f"{round(v):02x}" for v in _rgb(a) * (1 - t) + _rgb(b) * t)


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def eye4(n):
    return np.tile(np.eye(4), (n, 1, 1))


def move(x=0, y=0, z=0):
    x, y, z = np.broadcast_arrays(*map(np.atleast_1d, (x, y, z)))
    m = eye4(len(x))
    m[:, 0, 3], m[:, 1, 3], m[:, 2, 3] = x, y, z
    return m


def scale(x=1, y=None, z=None):
    x = np.atleast_1d(x)
    x, y, z = np.broadcast_arrays(x, x if y is None else np.atleast_1d(y), x if z is None else np.atleast_1d(z))
    m = eye4(len(x))
    m[:, 0, 0], m[:, 1, 1], m[:, 2, 2] = x, y, z
    return m


def turn(axis, degrees):
    a = np.radians(np.atleast_1d(np.asarray(degrees, float)))
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    m = eye4(len(a))
    m[:, i, i], m[:, j, j], m[:, i, j], m[:, j, i] = np.cos(a), np.cos(a), -np.sin(a), np.sin(a)
    return m


def polygon(pts):
    return "M" + "L".join(f"{x * UNIT:.0f} {y * UNIT:.0f}" for x, y in pts) + "z"


def keys(t, *pairs, ease=True):
    """Move between (time, value) marks, easing in and out of each one."""
    ts, vs = [p[0] for p in pairs], np.array([p[1] for p in pairs], float)
    i = np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(ts) - 2)
    a, b = np.array(ts)[i], np.array(ts)[i + 1]
    x = np.clip((t - a) / (b - a), 0, 1)
    x = smooth(x) if ease else x
    x = x.reshape(x.shape + (1,) * (vs.ndim - 1))
    return vs[i] * (1 - x) + vs[i + 1] * x


def drift(t, *pairs, soft=0.03):
    """Wander round a closed loop of (time, value) marks, cutting the corners: no stops, no jerks, no overshoot."""
    ts, vs = [p[0] for p in pairs], np.array([p[1] for p in pairs], float).reshape(len(pairs), -1)
    ts, vs = np.r_[ts[-1] - 1, ts, ts[0] + 1], np.r_[vs[-1:], vs, vs[:1]]
    d = np.linspace(-3, 3, 41)
    w = np.exp(-d * d / 2)
    out = np.stack([sum(k * np.interp((t + x * soft) % 1, ts, v) for x, k in zip(d, w / w.sum())) for v in vs.T], -1)
    return out[:, 0] if out.shape[1] == 1 else out


def glide(t, *pairs):
    """Pass through (time, value) marks without ever stopping or overshooting; times run from 0 to 1."""
    x, y = (np.array(v, float) for v in zip(*pairs))
    h, d = np.diff(x), np.diff(y) / np.diff(x)
    lap = np.r_[d[-1], d, d[0]]  # the loop closes, so the first mark continues the last one
    wide = np.r_[h[-1], h, h[0]]
    a, b, wa, wb = lap[:-1], lap[1:], wide[:-1], wide[1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.where(a * b > 0, 3 * (wa + wb) / ((2 * wb + wa) / a + (wb + 2 * wa) / b), 0)
    i = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(h) - 1)
    f = (t - x[i]) / h[i]
    return ((1 + 2 * f) * (1 - f) ** 2 * y[i] + f * (1 - f) ** 2 * h[i] * m[i] + f * f * (3 - 2 * f) * y[i + 1] + f * f * (f - 1) * h[i] * m[i + 1])
