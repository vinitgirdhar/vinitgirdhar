"""The stack as a planet of words, and the year of contributions."""
import json
from pathlib import Path

import numpy as np

from block import flat_path, layout
from engine import *


def year(theme):
    """Every day of the last twelve months: the flat calendar stands up and the camera flies through it."""
    data = json.loads((Path(__file__).parent / "year.json").read_text())
    days = [(w, d, n) for w, week in enumerate(data["weeks"]) for d, (_, n) in enumerate(week)]
    s = Scene(theme, 1200, 410, frames=84, seconds=18, title=f"{data['total']:,} contributions in the last twelve months", still_at=33)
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


SKILLS = ("PYTHON", "PYTORCH", "LANGGRAPH", "MCP", "TYPESCRIPT", "REACT", "NEXT.JS", "FLASK", "DOCKER", "NODE.JS", "PANDAS", "AWS",
          "NUMPY", "GEMINI", "N8N", "FIREBASE", "SCIKIT-LEARN", "TAILWIND", "GOOGLE CLOUD", "SQLITE", "NLP", "OCR", "LLAMA 3", "GPT-4O")
BANDS = ((62, 17, 0.8), (40, 25, -1), (14, 33, 1), (-13, 36, -1), (-39, 26, 1), (-62, 17, -0.8))


RING = ("MACHINE LEARNING", "AI AGENTS", "FULL STACK", "CLOUD + DEVOPS")


def skills(theme):
    """A planet with no surface, only words, in six bands that slide against each other, inside a yellow ring.

    Every letter of a band rides the same orbit, so the orbit is written once as CSS keyframes and each
    letter just starts at a different point of it.
    """
    s = Scene(theme, 1200, 590, frames=8, seconds=30, title="Stack: " + ", ".join(SKILLS), still_at=0)
    globe, away, steps, drop = 262, 1100, 48, 24

    def lean(x, z):
        x, z = np.radians(x), np.radians(z)
        return (np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
                @ np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]]))

    def screen(rot, p):
        x, y, z = rot @ p - (0, drop if rot is slope else 0, 0)
        f = 1.3 * (away - globe) / (away - z)
        return np.array([600 + x * f, 278 - y * f]) * UNIT

    slope = lean(13, 7)  # of the ring, which also hangs a little lower than the planet
    at = lambda radius, lat, spin: np.array([np.cos(lat) * np.sin(spin), np.sin(lat), np.cos(lat) * np.cos(spin)]) * radius

    def pose(rot, radius, lat, spin):
        """The flat matrix that lays a letter on the globe at this spot, and whether it faces us."""
        p, e = at(radius, lat, spin), 1e-3
        o = screen(rot, p)
        right = (screen(rot, at(radius, lat, spin + e / np.cos(lat))) - o) / (e * radius * UNIT)
        up = (screen(rot, at(radius, lat + e, spin)) - o) / (e * radius * UNIT)
        eye = np.array([0, 0, away]) - rot @ p
        return (*right, *-up, *o), float((rot @ (p / radius)) @ eye / np.linalg.norm(eye))

    def orbit_words(key, words, cap, lat, way, period, rot, radius, colour, ghost):
        """A closed band of whole words; returns the letters in front and the ones showing through from behind."""
        lat = np.radians(lat)
        ring = 2 * np.pi * radius * np.cos(lat)
        frames = {"f": [], "b": []}
        for i in range(steps + 1):
            m, facing = pose(rot, radius, lat, 2 * np.pi * i / steps * way)
            m = ",".join(f"{v:.3f}".rstrip("0").rstrip(".") for v in m)
            for side, seen in (("f", facing), ("b", -facing * ghost)):
                shown = max(0, min(1, seen * 2.2 / (ghost if side == "b" and ghost else 1))) * (ghost if side == "b" else 1)
                frames[side].append(f"{100 * i / steps:.4g}%{{transform:matrix({m});opacity:{shown:.2f}}}")
        sides = "fb" if ghost else "f"
        for side in sides:
            s.css.append(f"@keyframes {side}{key}{{{''.join(frames[side])}}}.{side}{key}{{animation:{side}{key} {period:.1f}s linear infinite}}")
        spare, x, piles = (ring - sum(layout(word, cap)[1] for word in words)) / len(words), 0, {"f": [], "b": []}
        for word in words:
            for ch, (off, w, _) in zip(word.replace(" ", ""), layout(word, cap)[0]):
                shape = f"g{key}{ord(ch)}"
                if not any(f'id="{shape}"' in d for d in s.defs):
                    s.shape(shape, flat_path(ch, -w / 2 * UNIT, cap / 2 * UNIT, cap * UNIT))
                turn_at = (x + off + w / 2) / ring
                delay = -(turn_at if way > 0 else 1 - turn_at) * period
                for side in sides:
                    piles[side].append(f'<g class="{side}{key}" style="animation-delay:{delay:.2f}s"><use href="#{shape}" color="{colour}" style="fill:{colour};stroke-width:0"/></g>')
            x += layout(word, cap)[1] + spare
        return "".join(piles["f"]), "".join(piles["b"])

    pool, front, back, tilt = list(SKILLS), "", "", lean(-14, -15)
    for b, (lat, cap, way) in enumerate(BANDS):
        ring, words, used = 2 * np.pi * globe * np.cos(np.radians(lat)), [], 0
        while used + layout(pool[0], cap)[1] + cap * 1.5 <= ring:
            used += layout(pool[0], cap)[1] + cap * 1.5
            words.append(pool[0])
            pool = pool[1:] + pool[:1]
        f, g = orbit_words(b, words, cap, lat, np.sign(way), s.seconds / abs(way) * (1.5 if b % 2 else 1.15), tilt, globe, s.ink, 0.2)
        front, back = front + f, back + g

    # the ring is round, so it never seems to move: only its lettering does
    wide, tall = 500, 32
    edge = lambda y, a: screen(slope, np.array([wide * np.sin(a), y, wide * np.cos(a)])) / UNIT
    strip = lambda a, b: polygon([edge(tall, k) for k in np.linspace(a, b, 60)] + [edge(-tall, k) for k in np.linspace(b, a, 60)])
    side = np.arccos(wide / away)  # where the ring turns away from us
    s.raw(f'<path class="n" d="{strip(side, 2 * np.pi - side)}" color="{mix(s.accent, s.page, 0.62)}"/>' + back + front)
    letters, _ = orbit_words("r", RING * 2, 35, 0, 1, 40, slope, wide, NIGHT, 0)
    s.raw(f'<path class="n" d="{strip(-side, side)}" color="{s.accent}"/>' + letters)
    s.raw(f'<path class="n" d="{flat_path("STACK", 20 * UNIT, 44 * UNIT, 24 * UNIT)}" color="{s.ink}" fill-rule="evenodd"/>')
    return s
