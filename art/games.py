"""Three games, three posters. In each one something refuses to stay inside its frame."""
import numpy as np

from engine import NIGHT, drift, keys, mix, move, smooth, turn
from film import Film, rounded, slab, words

SLOT = {"left": -0.16, "middle": 0, "right": 0.16}  # so that three cards in a row share the page's outer edges


def poster(theme, slot, colour, seconds, still_at):
    """A coloured panel facing the camera, 7.68 by 5 wide, whose face is the plane z=0."""
    s = Film(theme, 800, 592, seconds, still_at)
    s.look.update(haze=s.page, near=1, bounce=0.3)
    s.light((-0.4, 0.7, 0.9), 0.62, 0.55, spread=0.16)
    s.camera([0, 0, 14], [0, 0, 0], 2 * np.degrees(np.arctan(4 / 14)), middle=[0, 0, 0.5], reach=6)
    s.add(slab(rounded(7.68, 5, 0.12), 0.2, 0.02), move(SLOT[slot], -0.02, 0), colour)
    return s


def mafia(theme):
    """Cards are dealt out of the dark, straight over the edge of the frame. Everyone looks the same from behind."""
    s = poster(theme, "left", mix(*{"dark": ("#0d1117", "#ffffff"), "light": ("#ffffff", "#0d1117")}[theme], 0.1), 9, 0.26)
    t, deals = s.t, 4
    card, mark = slab(rounded(2.75, 3.95, 0.3), 0.07, 0.02), lambda ch: words(ch, 1.8, 0.03, 0.01) - [0, 0.9, 0, 0, 0, 0]
    ask, boss = mark("?"), mark("M")
    for i in range(deals):
        q = ((t - i / deals) % 1) * deals / 2  # a new card comes before the last one has left
        way = (-1) ** i
        x = keys(q, (0, 12 * way), (0.36, 0), (0.62, 0), (1, -12 * way), (2, -12 * way))  # far enough out to take the shadow along
        y = keys(q, (0, -2.5), (0.36, -0.05), (0.62, 0.05), (1, 7), (2, 7))
        z = 0.25 + 2.2 * np.sin(np.pi * np.clip(q / 0.36, 0, 1)) + keys(q, (0, 0), (0.62, 0), (1, 4), (2, 4))
        flip = 360 * smooth(q / 0.4) * way + (180 * smooth((q - 0.36) / 0.16) if i == 0 else 0)
        lift = 1.4 * np.sin(np.pi * np.clip((q - 0.36) / 0.16, 0, 1)) if i == 0 else 0
        m = move(x, y, z + lift) @ turn("z", 24 * way * (1 - smooth(q / 0.36)) + 50 * smooth((q - 0.62) / 0.38) * way) @ turn("y", flip)
        show = q < 1
        face = s.accent if i == 0 else "#ffffff"
        s.add(card, m, "#ffffff", show=show, gloss=0.15)
        s.add(ask, m @ move(z=0.02), NIGHT, show=show)
        if i == 0:
            s.add(slab(rounded(2.71, 3.91, 0.28), 0.02, 0.01), m @ move(z=-0.065) @ turn("y", 180) @ move(z=0.02), face, show=show, gloss=0.15, emit=0.1)
        s.add(boss if i == 0 else ask, m @ move(z=-0.07) @ turn("y", 180) @ move(z=0.035), NIGHT, show=show)
    return s


def imposter(theme):
    """Sixteen players turn together. Fifteen of them."""
    s = poster(theme, "middle", "#ffffff" if theme == "dark" else NIGHT, 7, 0)
    t, plain = s.t, mix(NIGHT, "#ffffff", 0.04 if theme == "dark" else 0.95)
    s.camera(np.c_[0.7 * np.sin(2 * np.pi * t), 0.4 * np.cos(2 * np.pi * t), np.full(s.n, 13.9)], [0, 0, 0], 2 * np.degrees(np.arctan(4 / 14)), middle=[0, 0, 0.5], reach=6)
    piece = slab(rounded(0.84, 0.84, 0.1), 0.24, 0.035) + [0, 0, 0.12, 0, 0, 0]
    for r in range(4):
        for c in range(4):
            odd, wave = (r, c) == (1, 2), (r + c) * 0.022
            go = smooth((t - 0.08 - wave) / 0.28) + smooth((t - 0.56 - wave) / 0.28)
            jump = drift(t, (0.02, 0), (0.27, 1), (0.52, 0), (0.75, 1), soft=0.05) if odd else 0
            rise = 0.62 + 0.25 * np.abs(np.sin(np.pi * go)) + (2.6 * jump if odd else 0)
            spin = turn("x", -360 * go) @ turn("z", 90 * go) if odd else turn("y", 180 * go)
            s.add(piece, move((c - 1.5) * 1.12 + 0.75 * jump, (1.5 - r) * 1.12 + 1.2 * jump, rise) @ spin, s.accent if odd else plain, gloss=0.35, emit=0.1 * odd)
    return s


def brain_glitch(theme):
    """Squares that refuse to agree on which way they turn."""
    s = poster(theme, "right", "#f7c325", 9, 0.16)
    t, layers = s.t, 11
    for k in range(layers):
        half = 1.95 - 0.165 * k
        ring = rounded(2 * half, 2 * half, 0.06).difference(rounded(2 * half - 0.19, 2 * half - 0.19, 0.03))
        angle = 90 * smooth((t - 0.02 - k * 0.018) / 0.32) + 90 * smooth((t - 0.48 - (layers - k) * 0.018) / 0.32) + 15 * np.sin(2 * np.pi * (t - k / layers)) * k / layers
        high = 0.3 + 0.13 * k + 0.5 * np.sin(2 * np.pi * (t - 0.05 * k)) * (k / layers) + 0.35
        s.add(slab(ring, 0.12, 0.02), move(SLOT["right"] + 0.05 * k * np.sin(2 * np.pi * t), 0.05 * k * np.cos(2 * np.pi * t), high) @ turn("z", angle), NIGHT if k % 2 == 0 else "#ffffff", gloss=0.3)
    return s
