"""The name, the year of contributions, the results and the skills."""
import json
from pathlib import Path

import numpy as np

from block import LIGHT, flat_path, layout
from engine import *


def hero(theme):
    """The name stays put. Everything behind it corkscrews away, and now and then it blows past the camera."""
    s = Scene(theme, 1200, 620, frames=120, seconds=16, title="Vinit Girdhar. Machine learning, agentic AI, full-stack. Mumbai.", still_at=17)
    t, layers, cap, mid = s.t, 64, 158 * UNIT, (480, 272)
    s.shape("name", flat_path("VINIT", 84 * UNIT, 250 * UNIT, cap) + flat_path("GIRDHAR", 84 * UNIT, 452 * UNIT, cap))
    vanish = orbit(t, (640, 280), (510, 225), 0.06)
    depth = np.linspace(0, 1, layers) ** 1.7 * 7
    whirl = 95 + 150 * np.exp(-(((t - 0.60) / 0.11) ** 2))
    twist = [whirl * (k / layers) ** 1.7 * np.sin(2 * np.pi * (t - k / layers * 0.5)) for k in range(layers)]
    tones = []
    for k in range(layers):
        far = k / layers
        glow = np.exp(-(((t * 4 + far) % 1 - 0.5) / 0.03) ** 2)  # light runs from the far end to the front
        tones.append([mix(s.tone(min(1, 1.05 * (1 - far) ** 0.9 + 0.14)), s.accent, g) for g in glow])
    s.echo("name", depth[1:], vanish, tones[1:], twist[1:], about=mid)
    for i in range(6):  # the blast: outlines that leave the name and fly past the viewer
        go = np.clip((t - 0.50 - i * 0.03) / 0.17, 0, 1)
        grow, fade = 1 + 5.5 * go ** 2.2, np.where((go > 0) & (go < 1), (1 - go) ** 1.8 * 0.8, 0)
        shift = s.transform("translate", np.rint(np.outer(1 - grow, np.array(mid) * UNIT)), 2)
        size = s.transform("scale", grow[:, None], 0.004)
        dim = s.animate("opacity", lambda k, f=fade: f"{f[k]:.2f}", fade[:, None], np.ones(s.n, bool), 0.02)
        s.raw(f'<g opacity="{fade[s.still_at]:.2f}">{dim}<g{shift[0]}>{shift[1]}<g{size[0]}>{size[1]}'
              f'<use href="#name" color="{s.accent if i % 3 == 0 else s.ink}" style="fill:none;stroke-width:3"/></g></g></g>')
    s.raw(f'<use href="#name" color="{s.ink}" style="fill:{s.ink}"/>')
    line = flat_path("MACHINE LEARNING / AGENTIC AI / FULL-STACK / MUMBAI", 86 * UNIT, 560 * UNIT, 25 * UNIT, gap=1.7, stroke=LIGHT)
    s.raw(f'<path class="n" d="{line}" color="{s.tone(0.8)}" fill-rule="evenodd"/>')
    return s


def title(text):
    """A section title wound around a drum. It rests facing you, then spins right round."""
    def draw(theme):
        s = Scene(theme, 1200, 250, frames=90, seconds=9, title=text.capitalize(), still_at=0)
        t, rows, radius, away = s.t, 11, 148, 520
        cap = min(74, 1130 / layout(text, 1)[1])
        s.shape("t", flat_path(text, 0, cap / 2 * UNIT, cap * UNIT))
        spin = 360 * (smooth((t - 0.30) / 0.26)) + 9 * np.sin(2 * np.pi * t)
        lean = 26 * np.sin(2 * np.pi * t)
        for k in sorted(range(rows), key=lambda k: -abs((k + rows // 2) % rows - rows // 2)):
            a = np.radians(k * 360 / rows + spin)
            size = away / (away + radius * (1 - np.cos(a)))
            shown = np.clip(np.cos(a), 0, 1)
            y = 125 + radius * np.sin(a) * size
            shift = s.transform("translate", np.rint(np.c_[4 + np.abs(lean * np.sin(a)) * 2, y] * UNIT), 0.8)
            press = s.transform("scale", np.c_[size, size * np.maximum(shown, 0.001)], 0.004)
            glow = np.where(shown > 0.04, 0.05 + 0.95 * shown ** 9, 0)
            dim = s.animate("opacity", lambda i, g=glow: f"{g[i]:.2f}", glow[:, None], np.ones(s.n, bool), 0.02)
            s.raw(f'<g{shift[0]} opacity="{glow[0]:.2f}">{shift[1]}{dim}<g{press[0]}>{press[1]}<use href="#t" color="{s.ink}" style="fill:{s.ink};stroke-width:0"/></g></g>')
        return s
    return draw


def year(theme):
    """Every day of the last twelve months: the flat calendar stands up and the camera flies through it."""
    data = json.loads((Path(__file__).parent / "year.json").read_text())
    days = [(w, d, n) for w, week in enumerate(data["weeks"]) for d, (_, n) in enumerate(week)]
    s = Scene(theme, 1200, 520, frames=84, seconds=18, title=f"{data['total']:,} contributions in the last twelve months", still_at=33)
    t = s.t
    # While anything stands, the camera stays right of the last week and in front of the last row, so
    # one painting order (left to right, back to front) is correct for the whole flight.
    eye = keys(t, (0, [0, 66, 4.2]), (0.08, [0, 66, 4.2]), (0.30, [31, 15, 21]), (0.48, [30, 2.6, 13]), (0.66, [37, 3.4, 6.5]),
               (0.78, [40, 12, 15]), (0.95, [0, 66, 4.2]), (1, [0, 66, 4.2]))
    look = keys(t, (0, [0, 0, 4]), (0.08, [0, 0, 4]), (0.30, [14, 1.5, 0]), (0.48, [21, 5, 0]), (0.66, [22, 4.2, 0]),
                (0.78, [14, 2, 0]), (0.95, [0, 0, 4]), (1, [0, 0, 4]))
    fov = keys(t, (0, 46), (0.08, 46), (0.30, 58), (0.48, 74), (0.66, 74), (0.78, 58), (0.95, 46), (1, 46))
    s.camera(eye, look, fov)
    s.slack = 3
    grow = keys(t, (0, 0), (0.10, 0), (0.30, 1), (0.78, 1), (0.92, 0), (1, 0))
    top = max(n for *_, n in days)
    half, low = 0.42, 2  # days with one or two contributions stay flat

    def tile(w, d):
        x, z = w - 26, d - 3
        return [[x - half, 0, z + half], [x + half, 0, z + half], [x + half, 0, z - half], [x - half, 0, z - half]]

    tone = lambda n: s.tone(0.30 + 0.70 * min(1, n / 24) if n else 0.11)
    for flat in range(low + 1):
        s.path([s.project(tile(w, d)) for w, d, n in days if n == flat], tone(flat), ' class="n"')
    for w, d, n in sorted((day for day in days if day[2] > low), key=lambda day: (day[1], day[0])):
        foot = np.broadcast_to(np.array(tile(w, d), float), (s.n, 4, 3))
        lid = foot.copy()
        lid[..., 1] = (grow * n ** 0.5 * 0.52 + 0.001)[:, None]
        paint = s.accent if n == top else tone(n)
        wall, edge = mix(s.page, paint, 0.75 if n == top else 0.5), f' style="stroke:{s.page};stroke-width:1.5"'
        a, b = s.project(foot), s.project(lid)
        s.path([np.stack([a[:, i], a[:, i + 1], b[:, i + 1], b[:, i]], 1) for i in (0, 1)], wall, edge)
        s.path([b], paint, edge)
    s.decal(f"{data['total']:,} CONTRIBUTIONS", 2.6, move(y=0.01, z=8.6) @ turn("x", -90), s.ink, two_sided=True)
    s.melt(s.h, sides=60, top=30, soft=60)
    return s


RESULTS = (("SMART INDIA HACKATHON", "GRAND FINALIST"), ("HACKX 2.0", "TOP 5"), ("COLLOQUIUM 26", "2ND PRIZE"),
           ("ITSAHACK 2.0", "3RD PLACE"), ("IJERT RESEARCH PAPER", "ACCEPTED"))


def results(theme):
    """A tower of square bars that wrings itself like a cloth while each bar rolls over to show its result."""
    s = Scene(theme, 1200, 640, frames=100, seconds=13, title="; ".join(f"{a}: {b}" for a, b in RESULTS), still_at=0)
    t = s.t
    s.slack = 2.4
    s.camera(np.c_[orbit(t, (0, 0.6), (2.4, 2.6), 0.0), np.full(s.n, 12.4)], [0, 0, 0], fov=55)
    wide, size, pitch = 10.4, 0.92, 1.12
    a, b = wide / 2, size / 2
    for i, (event, outcome) in sorted(enumerate(RESULTS), key=lambda r: -abs(r[0] - 2)):
        wring = np.exp(-(((t - 0.52 - i * 0.025) / 0.13) ** 2))
        yaw = 360 * smooth((t - 0.34 - i * 0.035) / 0.34) + 7 * np.sin(2 * np.pi * t - i * 0.7)
        roll = smooth((t - 0.10 - i * 0.025) / 0.12) + smooth((t - 0.74 - i * 0.025) / 0.12) + 2 * smooth((t - 0.40 - i * 0.03) / 0.3)
        bar = move(y=(2 - i) * pitch, z=-0.8 * wring) @ turn("y", yaw) @ turn("x", 90 * roll)
        for k in range(4):
            side = bar @ turn("x", -90 * k) @ move(z=b)
            won = k % 2 == 0
            face = (s.accent if i == 0 else s.ink) if won else s.tone(0.15)
            text = ("#0d1117" if i == 0 else s.page) if won else s.ink
            s.sheet([(-a, -b, 0), (a, -b, 0), (a, b, 0), (-a, b, 0)], side, face, lit=True, one_sided=True)
            s.decal(event, 0.325, side @ move(x=-a + 0.3, z=0.004), text, anchor=0)
            s.decal(outcome, 0.325, side @ move(x=a - 0.3, z=0.004), text, anchor=1)
        for x in (-1, 1):
            s.sheet([(x * a, -b, -b), (x * a, -b, b), (x * a, b, b), (x * a, b, -b)][::-x], bar, s.tone(0.45), one_sided=True)
    return s


SKILLS = ("PYTHON", "PYTORCH", "LANGGRAPH", "MCP", "TYPESCRIPT", "REACT", "NEXT.JS", "FLASK", "DOCKER", "NODE.JS", "PANDAS", "AWS",
          "NUMPY", "GEMINI", "N8N", "FIREBASE", "SCIKIT-LEARN", "TAILWIND", "GOOGLE CLOUD", "SQLITE", "NLP", "OCR", "LLAMA 3", "GPT-4O")
BANDS = ((62, 17, 0.8), (40, 25, -1), (14, 33, 1), (-13, 36, -1), (-39, 26, 1), (-62, 17, -0.8))


def skills(theme):
    """A globe with no surface: only the words, in six bands that slide against each other.

    Every letter of a band rides the same orbit, so the orbit is written once as CSS keyframes and each
    letter just starts at a different point of it.
    """
    s = Scene(theme, 1200, 640, frames=8, seconds=30, title="Stack: " + ", ".join(SKILLS), still_at=0)
    radius, away, steps, pool = 292, 900, 48, list(SKILLS)
    tilt_x, tilt_z = np.radians(-14), np.radians(-15)
    rot = (np.array([[np.cos(tilt_z), -np.sin(tilt_z), 0], [np.sin(tilt_z), np.cos(tilt_z), 0], [0, 0, 1]])
           @ np.array([[1, 0, 0], [0, np.cos(tilt_x), -np.sin(tilt_x)], [0, np.sin(tilt_x), np.cos(tilt_x)]]))

    def screen(p):
        x, y, z = rot @ p
        f = away / (away + radius - z)
        return np.array([600 + x * f * 1.16, 320 - y * f * 1.16]) * UNIT

    def pose(lat, spin):
        """The flat matrix that lays a letter on the globe at this spot, and whether it faces us."""
        at = lambda la, sp: np.array([np.cos(la) * np.sin(sp), np.sin(la), np.cos(la) * np.cos(sp)]) * radius
        p, e = at(lat, spin), 1e-3
        o = screen(p)
        right = (screen(at(lat, spin + e / np.cos(lat))) - o) / (e * radius * UNIT)
        up = (screen(at(lat + e, spin)) - o) / (e * radius * UNIT)
        n = rot @ (p / radius)
        eye = np.array([0, 0, away + radius]) - rot @ p
        return (*right, *-up, *o), float(n @ eye / np.linalg.norm(eye))

    back, front = [], []
    for b, (lat, cap, way) in enumerate(BANDS):
        lat, ring = np.radians(lat), 2 * np.pi * radius * np.cos(np.radians(lat))
        frames = {"f": [], "b": []}
        for i in range(steps + 1):
            m, facing = pose(lat, 2 * np.pi * i / steps * np.sign(way))
            m = ",".join(f"{v:.3f}".rstrip("0").rstrip(".") for v in m)
            pct = f"{100 * i / steps:.4g}%"
            frames["f"].append(f"{pct}{{transform:matrix({m});opacity:{max(0, min(1, facing * 2.2)):.2f}}}")
            frames["b"].append(f"{pct}{{transform:matrix({m});opacity:{max(0, min(1, -facing * 2.2)) * 0.2:.2f}}}")
        for side in "fb":
            s.css.append(f"@keyframes {side}{b}{{{''.join(frames[side])}}}.{side}{b}{{animation:{side}{b} {s.seconds / abs(way) * (1.5 if b % 2 else 1.15):.1f}s linear infinite}}")
        # fill the band with whole words, then stretch the gaps so that it closes
        words, used = [], 0
        while True:
            width = layout(pool[0], cap)[1] + cap * 1.5
            if used + width > ring:
                break
            used += width
            words.append(pool[0])
            pool = pool[1:] + pool[:1]
        spare, x = (ring - used) / len(words), 0
        period = s.seconds / abs(way) * (1.5 if b % 2 else 1.15)
        for word in words:
            colour = s.accent if word == "LANGGRAPH" else s.ink
            for ch, (off, w, polys) in zip(word.replace(" ", ""), layout(word, cap)[0]):
                key = f"g{b}{ord(ch)}"
                if not any(f'id="{key}"' in d for d in s.defs):
                    s.shape(key, flat_path(ch, -w / 2 * UNIT, cap / 2 * UNIT, cap * UNIT))
                turn_at = (x + off + w / 2) / ring
                delay = -(turn_at if way > 0 else 1 - turn_at) * period
                for side, pile in (("f", front), ("b", back)):
                    pile.append(f'<g class="{side}{b}" style="animation-delay:{delay:.2f}s"><use href="#{key}" color="{colour}" style="fill:{colour};stroke-width:0"/></g>')
            x += layout(word, cap)[1] + cap * 1.5 + spare
    s.raw("".join(back) + "".join(front))
    return s
