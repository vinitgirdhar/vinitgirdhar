"""The opening: a Mumbai local thunders into the station."""
from functools import reduce

import numpy as np
import shapely
from shapely.geometry import Polygon, box as rect

from block import GLYPHS, glyph, layout
from engine import NIGHT, drift, glide, mix, move, scale, smooth, turn
from film import Film, between, block, rod, rounded, slab, sweep, words

# the city's name in Devanagari, as on every station board: outlines in hundredths of its height
MUMBAI = """42,92 39,89 39,85 42,82 46,82 49,84 49,88 46,92; 152,94 148,98 143,100 137,100 131,97 127,93 127,87 128,81 131,75 0,75 0,66 13,66 13,48 12,47 6,46 5,45 6,40 9,36 15,30 21,29 22,31 23,39 39,39 39,21 34,18 37,13 40,15 44,15 47,12 47,10 45,8 42,7 37,7 29,10 21,16 16,10 25,3 38,0 48,1 52,3 55,6 56,10 55,15 53,18 49,21 50,66 90,66 89,58 81,61 71,60 67,58 64,55 61,51 60,47 61,42 63,37 66,32 70,30 75,28 81,27 89,30 90,19 99,19 99,66 132,66 132,62 118,62 113,60 111,56 110,50 112,44 116,39 121,38 134,38 137,35 137,32 134,28 130,27 125,32 122,33 118,33 114,30 113,26 116,21 121,19 125,18 132,11 142,4 146,12 141,15 134,20 140,23 144,27 146,33 146,40 143,44 139,46 123,47 120,49 120,51 121,53 123,53 142,53 142,66 153,66 153,75 141,75 136,85 136,89 139,92 143,92 146,89; 73,51 82,39 83,36 76,36 71,40 70,46; 78,54 84,53 90,49 90,43 87,39; 23,66 39,66 39,47 22,47"""
CARS = ("MACHINE LEARNING", "AGENTIC AI", "FULL STACK")
SIDE, EDGE = -1.9, -1.35  # where the train's wall and the edge of the platform are
APART = 520  # from one train to the next


def arrival(theme):
    s = Film(theme, 1692, 704, seconds=14, still_at=0)
    u, night = s.t, s.night
    s.look.update(haze=s.page if night else s.tone(0.035), thick=1 / 210, wet=True, rough=0.012, bounce=0.16 if night else 0.3, bloom=0.7 if night else 0.0, keep=1.0, cut=24)
    s.light((0.55, 0.75, 0.5), 0.6 if night else 0.5, 0.34 if night else 0.62)
    yaw = np.radians(drift(u, (0.0, 5), (0.08, 9), (0.2, 37), (0.32, 44), (0.42, 40), (0.52, 8), (0.62, 1), (0.85, 0)))
    eye = drift(u, (0.0, [4.4, 1.75, 0]), (0.2, [4.5, 1.7, 0.4]), (0.44, [4.8, 1.8, 0]), (0.56, [3.9, 2.3, 1]), (0.72, [2.3, 0.8, 2]), (0.86, [2.9, 0.95, 1.5]), soft=0.04)
    lean = drift(u, (0.0, 0), (0.15, -2), (0.44, 2), (0.72, 6), (0.9, 3))
    ahead = np.c_[-np.sin(yaw), 0.03 + 0 * u, -np.cos(yaw)]
    s.camera(eye, eye + ahead, 74, middle=eye + ahead * 12 - [0, 1, 0], reach=24, centre=(846, 400), roll=lean)
    white, glass = s.tone(0.9), s.tone(0.1)
    glow = "#fff1cf" if night else s.page

    # the city and the sea link, far enough away to only turn
    rng = np.random.default_rng(22)
    unit, around = block(1, 1, 1), -80.0
    while around < 110:
        wide, tall = rng.uniform(1.6, 4.2), rng.uniform(1.2, 6.2) if abs(around - 27) > 24 else rng.uniform(0.5, 1.4)
        a = np.radians(around + wide / 2)
        s.add(unit, move(-np.sin(a) * 480, 0, -np.cos(a) * 480) @ turn("y", np.degrees(a)) @ scale(480 * np.radians(wide * 0.92), 480 * np.tan(np.radians(tall)), 20),
              s.tone(0.05 + 0.05 * rng.random()), emit=0.5 if night else 0.0, cast=False, haze=False, lit_windows=night)
        around += wide
    bar = rod(1, 1)
    cable = lambda a, b, r, colour, **kw: s.add(bar, between(a, b) @ scale(r, 1, r), colour, cast=False, haze=False, **kw)
    along = np.array([-np.cos(np.radians(29)), 0, np.sin(np.radians(29))])
    for side in (14, 38):
        base = np.array([-np.sin(np.radians(side)) * 300, 8, -np.cos(np.radians(side)) * 300])
        top = base + [0, 78, 0]
        for way in (-1, 1):
            cable(base + along * way * 9 - [0, 8, 0], base + along * way * 9 + [0, 8, 0], 1.1, s.tone(0.5))
            cable(base + along * way * 9 + [0, 8, 0], top, 1.1, s.tone(0.5))
            for k in range(1, 12):
                cable(top - [0, k * 2.4, 0], base + along * k * way * 6, 0.16, s.tone(0.5))
        if night:
            cable(top, top + [0, 2.5, 0], 1.0, s.accent, emit=3)
    deck = [np.array([-np.sin(np.radians(k)) * 300, 8, -np.cos(np.radians(k)) * 300]) for k in (-8, 62)]
    cable(*deck, 1.0, s.tone(0.5))

    # the ground, the rails, the platform with its yellow line
    s.add(unit, move(0, -2.1, 0) @ scale(900, 1, 900), s.tone(0.03))
    s.add(unit, move(EDGE + 30, -1.1, 0) @ scale(60, 1.1, 900), s.tone(0.13 if night else 0.1), gloss=-0.9 if night else -0.35)
    s.add(unit, move(EDGE + 0.42, 0, 0) @ scale(0.5, 0.012, 900), s.accent, gloss=0.2)
    s.add(unit, move(EDGE + 0.06, -0.06, 0) @ scale(0.14, 0.064, 900), s.tone(0.45))
    for x in (-2.6, -4.2, -7.6, -9.2):
        s.add(unit, move(x, -1.0, 0) @ scale(0.09, 0.17, 900), s.tone(0.6), gloss=0.8)
    for z in np.arange(-80, 30, 0.75):
        for x in (-3.4, -8.4):
            s.add(unit, move(x, -1.1, z) @ scale(2.5, 0.12, 0.26), s.tone(0.16))

    # the train, and after it the next one: one long smooth run, so it never jerks
    run = glide(u, (0, -6), (0.08, -2), (0.2, 13), (0.33, 32), (0.45, 52), (0.51, 72), (0.56, 130), (0.66, 310), (0.78, 440), (0.9, 498), (1, APART - 6))
    turns = [layout(word, 1.25)[1] + 6.2 for word in CARS]
    total = sum(turns) + 0.5 * (len(CARS) - 1)
    nose = np.where(run - total < 12, run, run - APART)
    here = np.append(np.diff(nose) > 0, True)  # the frame in which one train becomes the next stays empty
    add = lambda mesh, x, y, z, colour, spin=None, **kw: s.add(mesh, move(x, y, nose + z) @ (np.eye(4) if spin is None else spin), colour, show=here, **kw)
    shell = rect(-3.2, -0.05, 0, 2.2).union(rect(-3.15, 1.5, -0.05, 3.3).buffer(-0.5).buffer(0.5, quad_segs=8))
    wall = turn("y", 90)
    pane, door, light = slab(rounded(1.05, 0.66, 0.09), 0.03, 0.012), slab(rounded(1.3, 2.35, 0.1), 0.03, 0.012), slab(rounded(0.5, 0.26, 0.08), 0.06, 0.02)
    at = 0.0
    for word, length in zip(CARS, turns):
        add(slab(shell, length, 0.06), SIDE, 0, at, white, gloss=0.25)
        add(unit, SIDE - 1.6, -0.9, at - length / 2, s.tone(0.12), scale(2.6, 0.9, length - 1))
        add(unit, SIDE + 0.004, 0.02, at - length / 2, s.accent, scale(0.02, 0.17, length - 0.16))
        for z in (1.9, length - 1.9):
            add(door, SIDE + 0.025, 1.25, at - z, glass, wall, gloss=0.9)
            add(pane, SIDE + 0.05, 1.85, at - z, glow, wall @ scale(0.72, 1.1, 1), emit=0.9 if night else 0)
        count = int((length - 6.2) / 1.5)
        for k in range(count):
            add(pane, SIDE + 0.025, 2.28, at - 3.1 - (k + 0.5) * (length - 6.2) / count, glow, wall, emit=0.9 if night else 0, gloss=0.5)
        add(words(word, 1.25, 0.05, 0.015, anchor=0), SIDE + 0.05, 0.42, at - 3.1, NIGHT if night else s.page, wall)
        if at:
            add(unit, SIDE - 1.6, 0.1, at + 0.25, s.tone(0.1), scale(2.2, 2.6, 0.7))
        at -= length + 0.5
    add(slab(rounded(2.9, 2.0, 0.3), 0.04, 0.02), SIDE - 1.6, 1.15, 0.03, s.accent)
    add(slab(rounded(2.5, 1.0, 0.16), 0.04, 0.02), SIDE - 1.6, 2.35, 0.05, glass, gloss=0.9)
    for x in (-2.5, -0.7):
        add(light, SIDE + x, 0.75, 0.07, "#ffffff", emit=9 if night else 1)

    # the roof over the platform and its lamps
    for z in np.arange(-96, 20, 8):
        s.add(unit, move(5.2, 4.75, z) @ scale(13.4, 0.22, 0.16), s.tone(0.3))
        s.add(bar, move(10.5, 0, z) @ scale(0.16, 4.8, 0.16), s.tone(0.45), gloss=0.5)
        for x in (1.2, 7.2):
            s.add(unit, move(x, 4.5, z + 4) @ scale(0.1, 0.07, 2.6), "#fff6e0" if night else s.tone(0.3), emit=3.2 if night else 0, cast=False)
    for x in (EDGE, 4.2, 10.5):
        s.add(unit, move(x, 4.9, -40) @ scale(0.16, 0.2, 130), s.tone(0.3))

    # the board with the name of the city
    spot = move(6.9, 1.15, -9.2) @ turn("y", -16)
    for x in (-1.75, 1.75):
        s.add(bar, spot @ move(x, -1.15, -0.1) @ scale(0.07, 1.4, 0.07), s.tone(0.6), gloss=0.5)
    s.add(slab(rounded(4.7, 2.4, 0.1), 0.14, 0.03), spot @ move(0, 1.15, 0), s.accent, emit=0.42 if night else 0.22)
    deva = [Polygon([tuple(float(v) / 100 for v in p.split(",")) for p in loop.split()]).buffer(0) for loop in MUMBAI.split(";")]
    name = reduce(lambda a, b: a.symmetric_difference(b), deva)
    s.add(slab(list(getattr(name, "geoms", [name])), 0.03), spot @ move(-0.767 * 1.04, 1.1, 0.03) @ scale(1.04), NIGHT)
    s.add(words("MUMBAI", 0.64, 0.03, 0.008), spot @ move(0, 0.3, 0.03), NIGHT)
    return s


ABOUT = (("BASE", "MUMBAI, INDIA"), ("STUDY", "B.TECH IT, FINAL YEAR, 2027"), ("COLLEGE", "ST. FRANCIS INST. OF TECH."), ("FOCUS", "ML, AGENTIC AI, FULL STACK"),
         ("NOW", "BUILDING LLM AGENTS"), ("MAIL", "GIRDHARVINIT786@GMAIL.COM"), ("OFF DUTY", "COOKING BUG-FREE BIRYANI"))
TRAIN = (".#################.################..", "##################.#################.", "##..##..##..##..##.##..##..##..##...#", "##..##..##..##..##.##..##..##..##...#",
         "#####################################", "#####################################", "...oo......oo.........oo......oo.....")


def board(theme):
    """The departures board: split flaps that hold the facts, until a train made of flaps drives across and wipes them."""
    columns, labels, tick, fall = 36, 9, 0.062, 0.15
    s = Film("dark", 1692, 618, seconds=15, still_at=0)
    s.look.update(haze=s.tone(0.03), cut=24, near=1, bounce=0.3, shutter=0.6)
    s.light((-0.25, 0.8, 0.75), 0.8, 0.5, spread=0.14)
    now = s.t * s.seconds
    swing = 2 * np.pi * s.t
    s.camera(np.c_[1.1 * np.sin(swing), 0.5 * np.cos(swing), np.full(s.n, 30)], [0, 0, 0], 2 * np.degrees(np.arctan(19.5 / 30)), middle=[0, 0, 0], reach=21)
    rng = np.random.default_rng(5)
    wide, tall, pitch, high = 0.94, 1.6, 1.02, 1.84
    half = rect(-wide / 2, 0.014, wide / 2, tall / 2).buffer(-0.07).buffer(0.07, quad_segs=3)
    up = slab(half, 0.05, 0.012)
    down = slab(Polygon([(x, -y) for x, y in half.exterior.coords]), 0.05, 0.012)
    s.add(slab(rounded(37.4, 13.4, 0.3), 0.3, 0.05), move(z=-0.35), s.tone(0.075), gloss=0.3)
    well = slab(rounded(wide + 0.05, tall + 0.06, 0.09, 3), 0.05)
    known = {}

    def ink(ch, top):
        """The upper or the lower half of a letter, set high enough that the hinge never runs through the bar of an 8."""
        if (ch, top) not in known:
            width, polys = glyph(ch)
            k = 0.92 / 7.2
            window = rect(-5, 0.014, 5, 5) if top else rect(-5, -5, 5, -0.014)
            parts = [shapely.affinity.affine_transform(p, [k, 0, 0, k, -width / 2 * k, -0.3]).intersection(window) for p in polys]
            parts = [q for p in parts for q in getattr(p, "geoms", [p]) if q.geom_type == "Polygon" and q.area > 1e-5]
            known[ch, top] = slab(parts, 0.012) + [0, 0, 0.012, 0, 0, 0] if parts else None
        return known[ch, top]

    def side(pose, state, top, show):
        """One side of a flap: the plate and its half of the letter."""
        (ch, label), full = state, state[0] == "#"
        s.add(up if top else down, pose, s.accent if full else s.tone(0.15 if top else 0.18), gloss=0.25, show=show, emit=0.15 * full)
        if ch in GLYPHS and ink(ch, top) is not None:
            s.add(ink(ch, top), pose, s.accent if label else "#ffffff", show=show, emit=0.2)

    enter, length = 6.6, len(TRAIN[0])
    for row, (label, value) in enumerate(ABOUT):
        for col, ch in enumerate(f"{label:{labels}}{value}".ljust(columns)):
            rest = (ch, col < labels)
            seen = [(-1.0, rest)]
            for step in range(length):  # the train drives in from the left, so its nose is the last column of the picture
                state = ("#", False) if TRAIN[row][length - 1 - step] in "#o" else (" ", False)
                if state != seen[-1][1]:
                    seen.append((enter + (col + step) * tick, state))
            back = enter + 2.6 + col * 0.055 + rng.random() * 0.25
            if seen[-1][1] != (" ", False):
                seen.append((enter + (col + length) * tick, (" ", False)))
            back = max(back, seen[-1][0] + 0.2)
            if ch != " ":
                for _ in range(rng.integers(3, 7)):
                    seen.append((back, (str(rng.choice(list("ABCDEFGHJKLMNPRSTUVXYZ0123456789"))), rest[1])))
                    back += 0.12
                seen.append((back, rest))
            at = move((col - (columns - 1) / 2) * pitch, (3 - row) * high, 0)
            s.add(well, at @ move(z=-0.04), s.tone(0.02))
            starts = [m for m, _ in seen] + [99.0]
            for k, (start, state) in enumerate(seen):
                # a flap hangs from the hinge and falls through half a turn; what it covers is there until it has landed
                side(at, state, True, (now >= start) & (now < starts[k + 1]))
                side(at, state, False, (now >= start + fall * (k > 0)) & (now < starts[k + 1] + fall))
                if k:
                    f = np.clip((now - start) / fall, 0, 1)
                    falling, angle = (now >= start) & (now < start + fall), 180 * f ** 1.6
                    side(at @ move(z=0.03) @ turn("x", angle), seen[k - 1][1], True, falling & (angle < 90))
                    side(at @ move(z=0.03) @ turn("x", angle - 180), state, False, falling & (angle >= 90))
    return s


STOPS = (("SMART INDIA HACKATHON", "GRAND FINALIST"), ("HACKX 2.0", "TOP 5"), ("COLLOQUIUM 26", "2ND PRIZE"), ("ITSAHACK 2.0", "3RD PLACE"), ("IJERT RESEARCH PAPER", "ACCEPTED"))


def route(theme):
    """A metro map with one stop per result. Then the camera falls into the map: the line is a rollercoaster, and you ride it."""
    s = Film(theme, 1692, 606, seconds=16, still_at=0)
    t, night = s.t, s.night
    s.look.update(haze=s.tone(0.02), thick=1 / 190, bounce=0.2, cut=24, wet=night, rough=0.05)
    s.light((-0.45, 0.8, 0.5), 0.8, 0.4, spread=0.05)
    gap, swing = 4.3, 0.75
    middles = np.array([(i - 2) * gap + 0.45 for i in range(5)])

    def track(x):
        """Where the line is at this x. From above it is the zigzag of a metro map; from the side it climbs and drops."""
        x = np.asarray(x, float)
        side = np.interp(x, np.r_[-60, np.ravel([(a + gap / 2 - swing, a + gap / 2 + swing) for a in middles[:-1]]), 60],
                         np.r_[swing, np.ravel([((-1) ** i * swing, -((-1) ** i) * swing) for i in range(4)]), swing])
        wave = (1 - np.cos(2 * np.pi * (x - middles[0]) / gap)) * np.clip((x + 13) / 4, 0, 1) * np.clip((14 - x) / 4, 0, 1)
        return np.stack([x, 0.42 + 0.74 * wave, side], -1)

    fine = np.arange(-34, 34.01, 0.04)
    d = np.linspace(-3, 3, 31)
    line = sum(w * track(fine + k * 0.2) for k, w in zip(d, np.exp(-d * d / 2) / np.exp(-d * d / 2).sum()))
    on = lambda x: np.stack([np.interp(x, fine, line[:, k]) for k in range(3)], -1)
    flat = np.tile([0, 0, 1.0], (len(fine), 1))
    s.add(sweep(line, flat, [(-0.2, -0.07), (0.2, -0.07), (0.2, 0), (-0.2, 0)]), None, s.accent, gloss=0.35)
    for side in (-0.17, 0.17):
        s.add(sweep(line + [0, 0.05, side], flat, [(-0.03, -0.05), (0.03, -0.05), (0.03, 0.02), (-0.03, 0.02)]), None, mix(s.accent, "#ffffff", 0.45), gloss=0.8)
    bar, unit = rod(1, 1, 16), block(1, 1, 1)
    for x in np.arange(-15, 15.1, 0.5):
        p = on(x)
        s.add(bar, between([x, 0, p[2]], p - [0, 0.06, 0]) @ scale(0.03, 1, 0.03), s.tone(0.45), gloss=0.4)
    s.add(unit, move(0, -0.2, 0) @ scale(400, 0.2, 400), s.tone(0.045), gloss=-0.5 if night else 0)
    for k in np.arange(-40, 41, 2.0):
        s.add(unit, move(k, 0, 0) @ scale(0.025, 0.004, 60), s.tone(0.14))
        s.add(unit, move(0, 0, k) @ scale(90, 0.004, 0.025), s.tone(0.14))
    for x in middles:
        for r, high, colour in ((0.44, 0.07, s.ink), (0.25, 0.085, s.page)):
            s.add(bar, move(*(on(x) + [0, 0.02, 0])) @ scale(r, high, r), colour)

    # the ride: wait at the first stop, over the hills, out of sight, and the next train pulls in
    ride = glide(t, (0, -11.6), (0.14, -11.2), (0.26, -9.2), (0.40, -4.4), (0.52, 0.4), (0.64, 5.2), (0.74, 9.6), (0.84, 15), (0.92, 21), (1, 28.4))
    shift = ride > 20  # from here on it is the next train, 40 behind
    ride = np.where(shift, ride - 40, ride)
    here = np.append(np.abs(np.diff(ride)) < 5, True)
    chased = np.where(t > 0.9, -12.0, np.clip(ride, -12, 11))
    soft = lambda v, w: np.stack([np.convolve(np.pad(c, w, mode="wrap"), np.hanning(2 * w + 1) / w, "valid") for c in np.atleast_2d(v.T)], -1)
    chased = soft(chased, 50)[:, 0]
    near = drift(t, (0, 0), (0.13, 0), (0.27, 1), (0.72, 1), (0.88, 0), soft=0.022)[:, None]
    sway = drift(t, (0.3, 0.5), (0.42, -0.6), (0.54, 0.6), (0.66, -0.5), soft=0.04)
    behind = soft(on(chased - 4.6), 36) + np.c_[0 * t, 1.55 + 0 * t, sway]
    ahead = soft(on(chased + 2.6), 24) + [0, 0.3, 0]
    high, down = np.array([0, 30.0, 0.9]), np.array([0, 0, 0.05])
    s.camera(high * (1 - near) + behind * near, down * (1 - near) + ahead * near, 45 + 33 * near[:, 0],
             middle=down * (1 - near) + ahead * near, reach=14 - 5 * near[:, 0], roll=near[:, 0] * sway * -9)

    for i, (event, outcome) in enumerate(STOPS):
        way, small, big = -1 if i % 2 == 0 else 1, 0.37, 0.72
        wide = max(layout(event, small)[1], layout(outcome, big)[1]) + 0.8
        rise = smooth((near[:, 0] - 0.25 - 0.06 * i) / 0.45)
        spot = np.array([middles[i], 0.06, way * 2.28]) * (1 - rise[:, None]) + np.array([middles[i] + 0.5, 1.75, way * (wide / 2 + 1.05)]) * rise[:, None]
        m = move(*spot.T) @ turn("y", -(76 if way < 0 else 104) * rise) @ turn("x", -90 * (1 - rise))
        plate, ink = (s.accent, NIGHT) if i == 0 else (s.tone(0.17 if night else 0.9), "#ffffff")
        for x in (-wide * 0.34, wide * 0.34):
            s.add(bar, m @ move(x, -3, -0.12) @ scale(0.045, 3, 0.045), s.tone(0.55), show=rise > 0.5)
        s.add(slab(rounded(wide, 1.96, 0.14), 0.1, 0.03), m, plate, gloss=0.2, emit=0.14 if night or not i else 0)
        s.add(words(event, small, 0.03, 0.006, anchor=0), m @ move(-wide / 2 + 0.4, 0.5 - small / 2, 0.03), ink, emit=0.25 if i else 0)
        s.add(words(outcome, big, 0.04, 0.01, anchor=0), m @ move(-wide / 2 + 0.4, -0.3 - big / 2, 0.04), ink, emit=0.25 if i else 0)
    s.add(words("ACHIEVEMENTS", 0.5, 0.05, 0.01, anchor=0), move(-11.75, 0.05, 2.5) @ turn("x", -90), s.ink)

    car = slab(rounded(1.02, 0.56, 0.16), 0.5, 0.05) + [0, 0.36, 0.25, 0, 0, 0]
    side_pane, end_pane = slab(rounded(0.66, 0.2, 0.05), 0.02, 0.006), slab(rounded(0.3, 0.24, 0.05), 0.02, 0.006)
    glass = "#fff1cf" if night else s.page
    for k in range(3):
        x = ride - k * 1.12
        a, b = on(x - 0.4), on(x + 0.4)
        d = b - a
        m = move(*((a + b) / 2).T) @ turn("y", np.degrees(np.arctan2(-d[:, 2], d[:, 0]))) @ turn("z", np.degrees(np.arctan2(d[:, 1], np.hypot(d[:, 0], d[:, 2]))))
        s.add(car, m, s.tone(0.95), gloss=0.5, show=here)
        for z, spin in ((0.262, 0), (-0.262, 180)):
            s.add(side_pane, m @ move(0, 0.44, z) @ turn("y", spin), glass, emit=0.9 if night else 0, show=here)
        for z, spin in ((0.522, 90), (-0.522, -90)):
            s.add(end_pane, m @ move(z, 0.42, 0) @ turn("y", spin), glass, emit=0.9 if night else 0, show=here)
    return s
