"""The stack as a planet of words, and the year of contributions."""
import json
from pathlib import Path

import numpy as np

from block import layout
from engine import NIGHT, drift, mix, move, scale, smooth, turn
from film import Film, block, rounded, slab, sweep, words


def year(theme):
    """Every day of the last twelve months: the flat calendar grows into a city, and the camera flies through its streets."""
    data = json.loads((Path(__file__).parent / "year.json").read_text())
    days = [(w - 26, d - 3, n) for w, week in enumerate(data["weeks"]) for d, (_, n) in enumerate(week)]
    s = Film(theme, 1692, 606, seconds=16, still_at=0.3)
    t, night = s.t, s.night
    top = max(days, key=lambda day: day[2])
    s.look.update(haze=s.page, thick=1 / 75 if night else 1 / 260, bounce=0.18, cut=24, wet=night, rough=0.03, bloom=0.5 if night else 0)
    s.light((-0.5, 0.8, 0.45), 0.95 if night else 0.66, 0.5 if night else 0.36, spread=0.05)
    # the camera swings round a point: how far away, from which side, how high above the ground
    spot = drift(t, (0, [0, 0, 3.1]), (0.1, [0, 0, 3.1]), (0.24, [-8, 1, 0.5]), (0.38, [4, 1.8, 0]), (0.52, [17, 3, 0]), (0.66, [20, 3.4, 0]), (0.78, [10, 1.5, 1]), (0.9, [0, 0, 3.1]))
    away = drift(t, (0, 52), (0.1, 52), (0.24, 24), (0.38, 13), (0.52, 14), (0.66, 17), (0.78, 30), (0.9, 52))
    side = np.radians(drift(t, (0, 0), (0.1, 0), (0.24, -44), (0.38, -50), (0.52, -24), (0.66, 42), (0.78, 30), (0.9, 0), soft=0.035))
    lift = np.radians(drift(t, (0, 87), (0.1, 87), (0.24, 36), (0.38, 15), (0.52, 13), (0.66, 21), (0.78, 45), (0.9, 87)))
    eye = spot + away[:, None] * np.c_[np.cos(lift) * np.sin(side), np.sin(lift), np.cos(lift) * np.cos(side)]
    s.camera(eye, spot, drift(t, (0, 57), (0.1, 57), (0.38, 66), (0.66, 62), (0.9, 57)), middle=spot, reach=drift(t, (0, 29), (0.1, 29), (0.38, 17), (0.66, 17), (0.9, 29)),
             roll=drift(t, (0, 0), (0.1, 0), (0.26, -5), (0.45, 4), (0.64, -4), (0.84, 0)))
    unit, tile = block(1, 1, 1), slab(rounded(0.86, 0.86, 0.1, 3), 0.12, 0.03)
    tower = slab(rounded(0.84, 0.84, 0.1, 3), 1, 0)
    lay = turn("x", -90)
    s.add(unit, move(0, -0.3, 0) @ scale(400, 0.2, 400), s.tone(0.05), gloss=-0.5 if night else 0)
    for w, d, n in days:
        tone = s.accent if n == top[2] else s.tone(0.28 + 0.72 * min(1, n / 24) if n else 0.13 if night else 0.18)
        # the city grows outwards from the first week, like a wave
        late = 0.0035 * (w + 26) / 2
        up = smooth((t - 0.1 - late) / 0.14) * (1 - smooth((t - 0.72 - late) / 0.14))
        high = up * (n ** 0.5 * 0.62 if n else 0)
        s.add(tile, move(w, high, d) @ lay, tone, gloss=0.25, emit=(0.6 if night else 0.2) * (n == top[2]))
        if n:
            s.add(tower, move(w, high - 0.06, d) @ lay @ scale(1, 1, np.maximum(high, 1e-3)), tone if n == top[2] else mix(s.page, tone, 0.8), gloss=0.15, emit=(0.35 if night else 0.2) * (n == top[2]))
    s.add(words(f"{data['total']:,} CONTRIBUTIONS", 2.5, 0.25, 0.04), move(0, -0.02, 8.3) @ lay, s.ink)
    return s


SKILLS = ("PYTHON", "PYTORCH", "LANGGRAPH", "MCP", "TYPESCRIPT", "REACT", "NEXT.JS", "FLASK", "DOCKER", "NODE.JS", "PANDAS", "AWS",
          "NUMPY", "GEMINI", "N8N", "FIREBASE", "SCIKIT-LEARN", "TAILWIND", "GOOGLE CLOUD", "SQLITE", "NLP", "OCR", "LLAMA 3", "GPT-4O")
BANDS = ((62, 0.17, 1), (40, 0.25, -1), (14, 0.33, 1), (-13, 0.36, -1), (-39, 0.26, 1), (-62, 0.17, -1))  # latitude, size, way round


RING = ("MACHINE LEARNING", "AI AGENTS", "FULL STACK", "CLOUD + DEVOPS")


def skills(theme):
    """A planet with no surface, only words, in six bands that slide against each other, inside a yellow ring."""
    s = Film(theme, 1692, 832, seconds=24, still_at=0)
    t, night = s.t, s.night
    globe, wide = 2.62, 5.0
    s.look.update(haze=s.page, bounce=0.35, near=1, shutter=0.5)
    s.light((-0.4, 0.55, 0.75), 0.75, 0.45, spread=0.12)
    s.camera([0, 0, 11], [0, 0, 0], 57.7, middle=[0, 0, 0], reach=6.2, centre=(846, 392))
    lean = lambda x, z: turn("z", z) @ turn("x", x)

    def band(words_, cap, lat, turns, tilt, radius, colour, copies=1, thick=0.05, behind=None, **kw):
        """Whole words round a circle of latitude; turns: how often it goes round in one showing of the film."""
        lat = np.radians(lat)
        ring = 2 * np.pi * radius * np.cos(lat)
        spin = tilt @ turn("y", 360 * turns * t)
        spare, x = (ring / copies - sum(layout(word, cap)[1] for word in words_)) / len(words_), 0
        for word in words_:
            for ch, (off, w, _) in zip(word.replace(" ", ""), layout(word, cap)[0]):
                mesh = letters.setdefault((ch, cap, thick), words(ch, cap, thick, cap / 40) - [0, cap / 2, 0, 0, 0, 0])
                for copy in range(copies):
                    m = spin @ turn("y", (x + off + w / 2) / ring * 360 + copy * 360 / copies) @ turn("x", -np.degrees(lat)) @ move(z=radius)
                    s.add(mesh, m, colour, **kw)
                    if behind:  # seen through the planet from the back, a word is only a shadow of itself
                        s.add(mesh, m @ move(z=-thick), behind)
            x += layout(word, cap)[1] + spare

    letters, pool, tilt = {}, list(SKILLS), lean(-14, -15)
    for lat, cap, way in BANDS:
        ring, chosen, used = 2 * np.pi * globe * np.cos(np.radians(lat)), [], 0
        while used + (need := layout(pool[0], cap)[1] + cap * 1.5) <= ring:
            used += need
            chosen.append(pool[0])
            pool = pool[1:] + pool[:1]
        band(chosen, cap, lat, way, tilt, globe, s.ink, gloss=0.3, emit=0.12 if night else 0, behind=s.tone(0.2))

    # the ring: a hoop of sheet metal with the lettering standing on it
    slope = move(y=-0.24) @ lean(13, 7)
    a = np.linspace(0, 2 * np.pi, 241)
    hoop = np.c_[wide * np.sin(a), 0 * a, wide * np.cos(a)]
    s.add(sweep(hoop, np.c_[np.sin(a), 0 * a, np.cos(a)], [(-0.05, -0.33), (0, -0.33), (0, 0.33), (-0.05, 0.33)]), slope, s.accent, gloss=0.25, emit=0.1)
    s.add(words("STACK", 0.24, 0.02, anchor=0), move(-5.86, 2.3, 0), s.ink, emit=0.2)
    band(RING, 0.36, 0, 0.5, slope, wide, NIGHT, copies=2)
    return s
