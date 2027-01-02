"""The opening: a Mumbai local thunders into the station, then the camera spins right round after it."""
import numpy as np

from block import GLYPHS, glyph, layout
from engine import *
from shapely.geometry import Polygon
from shapely.geometry import box as rect

# the city's name in Devanagari, as on every station board: outlines in hundredths of its height
MUMBAI = """42,92 39,89 39,85 42,82 46,82 49,84 49,88 46,92; 152,94 148,98 143,100 137,100 131,97 127,93 127,87 128,81 131,75 0,75 0,66 13,66 13,48 12,47 6,46 5,45 6,40 9,36 15,30 21,29 22,31 23,39 39,39 39,21 34,18 37,13 40,15 44,15 47,12 47,10 45,8 42,7 37,7 29,10 21,16 16,10 25,3 38,0 48,1 52,3 55,6 56,10 55,15 53,18 49,21 50,66 90,66 89,58 81,61 71,60 67,58 64,55 61,51 60,47 61,42 63,37 66,32 70,30 75,28 81,27 89,30 90,19 99,19 99,66 132,66 132,62 118,62 113,60 111,56 110,50 112,44 116,39 121,38 134,38 137,35 137,32 134,28 130,27 125,32 122,33 118,33 114,30 113,26 116,21 121,19 125,18 132,11 142,4 146,12 141,15 134,20 140,23 144,27 146,33 146,40 143,44 139,46 123,47 120,49 120,51 121,53 123,53 142,53 142,66 153,66 153,75 141,75 136,85 136,89 139,92 143,92 146,89; 73,51 82,39 83,36 76,36 71,40 70,46; 78,54 84,53 90,49 90,43 87,39; 23,66 39,66 39,47 22,47"""
CARS = ("MACHINE LEARNING", "AGENTIC AI", "FULL STACK")
SIDE, EDGE = -1.9, -1.35  # where the train's wall and the edge of the platform are
REACH = 420


def arrival(theme):
    s = Scene(theme, 1200, 500, frames=240, seconds=16, title="Mumbai, India. Machine learning, agentic AI and full-stack work, rolling in.", still_at=0)
    u = (s.t + 0.205) % 1
    s.slack = 1.8
    here = np.array([4.4, 1.75, 0])
    yaw = np.radians(glide(u, (0, 0), (0.14, 1), (0.21, 4), (0.31, 46), (0.44, 50), (0.485, 64), (0.512, 112), (0.54, 147), (0.58, 163), (0.65, 183), (0.72, 268), (0.79, 338), (0.86, 357), (1, 360)))
    shake = 0.035 * np.exp(-(((u - 0.23) / 0.05) ** 2)) * np.sin(70 * np.pi * u)
    eye = here + np.c_[0 * u, shake, 0 * u]
    s.camera(eye, eye + np.c_[-np.sin(yaw), 0.035 + 0 * u, -np.cos(yaw)], fov=74, centre=(600, 290))

    def cut(p, q):
        """A straight edge per keyframe, trimmed to a little more than the camera can see, and whether any of it is left.

        Trimming it at the sides too keeps the ends from leaping when the camera swings past the end of the line.
        """
        p, q = (np.broadcast_to(np.asarray(v, float), (s.n, 3)) for v in (p, q))
        (px, _, pz), (qx, _, qz) = (np.einsum("nij,nj->in", s.basis, v - s.eye) for v in (p, q))
        first, last = np.zeros(s.n), np.ones(s.n)
        for a, b in ((3 * pz - px, 3 * qz - qx), (3 * pz + px, 3 * qz + qx)):
            at = a / np.where(np.abs(a - b) < 1e-9, 1e-9, a - b)
            first, last = np.where(a < 0, np.maximum(first, at), first), np.where(b < 0, np.minimum(last, at), last)
            last = np.where((a < 0) & (b < 0), -1, last)
        seen = first < last
        last = np.where(seen, last, first)
        return p + (q - p) * first[:, None], p + (q - p) * last[:, None], seen

    def strip(p0, p1, q0, q1, colour, extra=' class="n"'):
        """A long band between the edges p and q, which run the same way."""
        a, b, seen = cut(p0, p1)
        c, d, also = cut(q0, q1)
        s.path([s.flat(s.view(np.stack([a, b, d, c], 1)))], colour, extra, seen & also)

    def rule(p, q, colour, width):
        a, b, seen = cut(p, q)
        s.path([s.flat(s.view(np.stack([a, b], 1)))], colour, f' class="l" style="stroke-width:{width * UNIT}"', seen, closed=False)

    # the city, far enough away to only turn
    rng = np.random.default_rng(22)
    around = 0.0
    while around < 360:
        wide = rng.uniform(2.2, 5.5)
        tall = rng.uniform(1.2, 5.5) if 75 < around < 318 else rng.uniform(0.4, 1.3)
        a, b = np.radians(around), np.radians(around + wide * 0.94)
        foot = [[-np.sin(k) * 500, 0, -np.cos(k) * 500] for k in (a, b)]
        high = 500 * np.tan(np.radians(tall))
        pts = np.array([foot[0], foot[1], [foot[1][0], high, foot[1][2]], [foot[0][0], high, foot[0][2]]])
        s.sheet(pts, None, s.tone(0.09 + 0.05 * rng.random()), ' class="n"')
        around += wide
    # the sea link: two towers and their cables
    for side in (17, 41):
        base = np.array([-np.sin(np.radians(side)) * 300, 8, -np.cos(np.radians(side)) * 300])
        along = np.array([-np.cos(np.radians(29)), 0, np.sin(np.radians(29))])
        top = base + [0, 74, 0]
        for k in range(-6, 7):
            if k:
                rule(top - [0, abs(k) * 2.2, 0], base + along * k * 10, s.tone(0.36), 1)
        for lean in (-1, 1):
            rule(base + along * lean * 9 - [0, 8, 0], base + along * lean * 9 + [0, 8, 0], s.tone(0.6), 3)
            rule(base + along * lean * 9 + [0, 8, 0], top, s.tone(0.6), 3)
    deck = [np.array([-np.sin(np.radians(k)) * 300, 8, -np.cos(np.radians(k)) * 300]) for k in (-6, 62)]
    rule(*deck, s.tone(0.6), 3)

    # the ground: the track bed, the rails, and the platform with its yellow line
    for x in (-2.6, -4.2, -7.6, -9.2):
        rule([x, -1.1, -REACH], [x, -1.1, REACH], s.tone(0.55), 2)
    for near, far in ((EDGE, 3.6), (3.6, 5.2), (5.2, 60)):  # in three lanes, so that one of them is always wholly in front of the camera
        strip([near, 0, -REACH], [near, 0, REACH], [far, 0, -REACH], [far, 0, REACH], s.tone(0.07), "")
    for z in np.arange(-66, 67, 6):
        rule([EDGE, 0, z], [15, 0, z], s.tone(0.16), 1)
    strip([EDGE + 0.12, 0.002, -REACH], [EDGE + 0.12, 0.002, REACH], [EDGE + 0.62, 0.002, -REACH], [EDGE + 0.62, 0.002, REACH], s.accent)

    # the train: one speed, from a roar to a crawl and back, so it never jerks
    pace = glide(u, (0, 0.3), (0.12, 0.2), (0.20, 0.1), (0.46, 0.1), (0.62, 0.8), (0.74, 0.8), (0.80, 0.45), (1, 0.3))
    order = np.argsort((u[:-1] + 0.25) % 1)  # the next train takes over while the camera looks the other way
    gone = np.zeros(s.n)
    gone[order] = np.cumsum(pace[order])
    gone[-1] = gone[0]
    lens = [layout(word, 1.25)[1] + 6.2 for word in CARS]
    arrive = np.interp(0.455, (u[order] + 0.25) % 1, gone[order])
    nose = (gone - arrive) * 7.4 - 10.8
    at = lambda z, x=SIDE: np.stack([np.full(s.n, x), 0 * u, nose + z], -1)
    low, high = np.array([0, -0.05, 0]), np.array([0, 2.95, 0])
    body, glass, mark = s.tone(0.93), s.tone(0.16), s.page
    start = 0.0
    coaches = []
    for word, length in zip(CARS, lens):
        coaches.append((word, start, length))
        start -= length + 0.5
    for word, z, length in reversed(coaches):
        a, b = at(z), at(z - length)
        strip(a + low, b + low, a + high, b + high, body)
        strip(a + [0, 0.02, 0], b + [0, 0.02, 0], a + [0, 0.17, 0], b + [0, 0.17, 0], s.accent)
        for door in (z - 1.2, z - length + 2.5):
            strip(at(door) + [0, 0, 0], at(door - 1.4) + [0, 0, 0], at(door) + [0, 2.45, 0], at(door - 1.4) + [0, 2.45, 0], glass)
        count = int((length - 6.2) / 1.5)
        for k in range(count):
            w = z - 3.1 - k * (length - 6.2) / count
            strip(at(w) + [0, 1.95, 0], at(w - 1.15) + [0, 1.95, 0], at(w) + [0, 2.6, 0], at(w - 1.15) + [0, 2.6, 0], glass)
        for off, _, polys in layout(word, 1.25)[0]:
            loops = [np.stack([at(z - 2.95 - off - x) + [0, 0.42 + y, 0] for x, y in list(ring.coords)[:-1]], 1)
                     for p in polys for ring in (p.exterior, *p.interiors)]
            s.face(loops, loops[0], mark, ' class="n" fill-rule="evenodd"', lit=False, two_sided=True)
    # its two ends
    w = SIDE - 3.2
    for end, way in ((0.01, 1), (start + 0.49, -1)):
        for box, colour in (((0, -0.05, 3.2, 2.95), s.accent), ((0.25, 1.35, 2.95, 2.5), NIGHT), ((0.3, 0.45, 0.8, 0.8), "#ffffff"), ((2.4, 0.45, 2.9, 0.8), "#ffffff")):
            a, low_y, b, high_y = box
            p = np.stack([at(end, w + x) + [0, y, 0] for x, y in ((a, low_y), (b, low_y), (b, high_y), (a, high_y))[::way]], 1)
            s.face([p], p, colour, ' class="n"', lit=False)

    # the roof and its pillars, then the board with the name of the city
    for z in np.arange(-63, 64, 9):
        rule([EDGE, 4.9, z], [15, 5.6, z], s.tone(0.3), 2)
        rule([11, 0, z], [11, 5.4, z], s.tone(0.42), 5)
    strip([EDGE, 4.6, -REACH], [EDGE, 4.6, REACH], [EDGE, 5.05, -REACH], [EDGE, 5.05, REACH], s.tone(0.22))
    board = move(7.0, 1.15, -9.4) @ turn("y", -14)
    for x in (-1.75, 1.75):
        s.sheet([(x - 0.07, -1.15, 0), (x + 0.07, -1.15, 0), (x + 0.07, 0, 0), (x - 0.07, 0, 0)], board, s.tone(0.6), ' class="n"')
    s.sheet([(-2.3, 0, 0), (2.3, 0, 0), (2.3, 2.3, 0), (-2.3, 2.3, 0)], board, s.accent, ' class="n"')
    deva = [[tuple(float(v) / 100 for v in p.split(",")) for p in loop.split()] for loop in MUMBAI.split(";")]
    loops = [s.place([((x - 0.767) * 1.02, 1.1 + y * 1.02, 0.01) for x, y in loop], board) for loop in deva]
    s.face(loops, loops[0], NIGHT, ' class="n" fill-rule="evenodd"', lit=False, two_sided=True)
    s.decal("MUMBAI", 0.62, board @ move(0, 0.58, 0.01), NIGHT)
    return s


ABOUT = (("BASE", "MUMBAI, INDIA"), ("STUDY", "B.TECH IT, FINAL YEAR, 2027"), ("COLLEGE", "ST. FRANCIS INST. OF TECH."), ("FOCUS", "ML, AGENTIC AI, FULL STACK"),
         ("NOW", "BUILDING LLM AGENTS"), ("MAIL", "GIRDHARVINIT786@GMAIL.COM"), ("OFF DUTY", "COOKING BUG-FREE BIRYANI"))
TRAIN = (".#################.################..", "##################.#################.", "##..##..##..##..##.##..##..##..##...#", "##..##..##..##..##.##..##..##..##...#",
         "#####################################", "#####################################", "...oo......oo.........oo......oo.....")


def board(theme):
    """The departures board: split flaps that hold the facts, until a train made of flaps drives across and wipes them."""
    columns, labels, seconds, tick = 36, 9, 15, 0.062
    s = Scene("dark", 1200, 7 * 56 + 46, frames=2, seconds=seconds, title=". ".join(f"{a.capitalize()}: {b}" for a, b in ABOUT))
    wide, tall, pitch = 29.4, 50, 32
    rng = np.random.default_rng(5)
    known = {}

    def half(state, top):
        """The id of half a flap. A state is a letter and its colour; a whole yellow flap is a letter too."""
        key = (state, top)
        if key not in known:
            known[key] = f"{'t' if top else 'b'}{len(known)}"
            (ch, paint), cut = state, 0.4
            x0, x1, y0, y1 = -wide / 2, wide / 2, *((-tall / 2, -cut) if top else (cut, tall / 2))
            plate = s.accent if ch == "#" else s.tone(0.13 if top else 0.155)
            out = f'<path class="n" d="{polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])}" color="{plate}"/>'
            if ch in GLYPHS:
                cap = 28  # set 3 above the middle, so that the hinge never runs through the bar of an 8
                width, polys = glyph(ch)
                k = cap / 7.2
                window = rect(-50, cut, 50, 50) if top else rect(-50, -50, 50, -cut)
                for poly in polys:
                    whole = Polygon([((x - width / 2) * k, y * k - cap / 2 + 3) for x, y in poly.exterior.coords], [[((x - width / 2) * k, y * k - cap / 2 + 3) for x, y in hole.coords] for hole in poly.interiors])
                    part = whole.intersection(window)
                    for piece in getattr(part, "geoms", [part]):
                        if piece.geom_type == "Polygon" and not piece.is_empty:
                            d = "".join(polygon([(x, -y) for x, y in list(ring.coords)[:-1]]) for ring in (piece.exterior, *piece.interiors))
                            out += f'<path class="n" d="{d}" color="{s.accent if paint else s.ink}" fill-rule="evenodd"/>'
            s.defs.append(f'<g id="{known[key]}">{out}</g>')
        return "#" + known[key]

    def swap(marks, ids):
        """Show another half flap from each of these times on."""
        return (f'<animate attributeName="href" dur="{seconds}s" repeatCount="indefinite" calcMode="discrete" '
                f'keyTimes="{";".join(f"{m / seconds:.4f}" for m in marks)}" values="{";".join(ids)}"/>')

    edge = polygon([(12, 1), (1188, 1), (1199, 12), (1199, s.h - 12), (1188, s.h - 1), (12, s.h - 1), (1, s.h - 12), (1, 12)])
    s.raw(f'<path d="{edge}" color="{s.tone(0.045)}" style="stroke:{s.tone(0.2)};stroke-width:3"/>')
    enter, length, fall = 6.6, len(TRAIN[0]), 0.1
    for row, (label, value) in enumerate(ABOUT):
        text = f"{label:{labels}}{value}".ljust(columns)
        for col, ch in enumerate(text):
            rest = (ch, col < labels)
            seen = [(0.0, rest)]
            # the train drives in from the left, so its nose is the last column of the picture
            for step in range(length):
                part = TRAIN[row][length - 1 - step]
                state = ("#", False) if part in "#o" else (" ", False)
                if state != seen[-1][1]:
                    seen.append((enter + (col + step) * tick, state))
            back = enter + 2.6 + col * 0.055 + rng.random() * 0.25
            if seen[-1][1] != (" ", False):
                seen.append((enter + (col + length) * tick, (" ", False)))
            back = max(back, seen[-1][0] + 0.2)
            if ch != " ":
                for k in range(rng.integers(3, 7)):
                    seen.append((back, (str(rng.choice(list("ABCDEFGHJKLMNPRSTUVXYZ0123456789"))), rest[1])))
                    back += 0.115
                seen.append((back, rest))
            x, y = (600 + (col - (columns - 1) / 2) * pitch) * UNIT, (23 + 28 + row * 56) * UNIT
            top, bottom = half(rest, True), half(rest, False)
            if len(seen) == 1:
                s.raw(f'<g transform="translate({x:.0f} {y})"><use href="{top}"/><use href="{bottom}"/></g>')
                continue
            times, states = [m for m, _ in seen], [half(k, True) for _, k in seen]
            lows = [half(k, False) for _, k in seen]
            flap, flap_at, press, press_at = [bottom], [0.0], ["1 1"], [0.0]
            for k in range(1, len(seen)):
                at = times[k]
                quick = min(fall, 0.9 * (times[k + 1] - at)) if k + 1 < len(seen) else fall
                flap += [states[k - 1], lows[k]]
                flap_at += [at, at + quick / 2]
                press += ["1 1", "1 1", "1 0", "1 1"]
                press_at += [at - 0.001, at, at + quick / 2, at + quick]
            landed = [0.0] + [flap_at[2 * k] + (flap_at[2 * k] - flap_at[2 * k - 1]) for k in range(1, len(seen))]
            s.raw(f'<g transform="translate({x:.0f} {y})"><use href="{top}">{swap(times, states)}</use><use href="{bottom}">{swap(landed, lows)}</use>'
                  f'<use href="{bottom}">{swap(flap_at, flap)}<animateTransform attributeName="transform" type="scale" dur="{seconds}s" repeatCount="indefinite" '
                  f'keyTimes="{";".join(f"{m / seconds:.5f}" for m in press_at)};1" values="{";".join(press)};1 1"/></use></g>')
    return s


STOPS = (("SMART INDIA HACKATHON", "GRAND FINALIST"), ("HACKX 2.0", "TOP 5"), ("COLLOQUIUM 26", "2ND PRIZE"), ("ITSAHACK 2.0", "3RD PLACE"), ("IJERT RESEARCH PAPER", "ACCEPTED"))


def route(theme):
    """A metro map with one stop per result. Then the map stands up, the line turns into a rollercoaster, and you ride it."""
    s = Scene(theme, 1200, 430, frames=200, seconds=17, title="Achievements. " + ". ".join(f"{a}: {b}" for a, b in STOPS), still_at=0)
    t = s.t
    s.slack = 3
    rise = keys(t, (0, 0), (0.17, 0), (0.31, 1), (0.76, 1), (0.90, 0), (1, 0))
    gap, swing = 4.3, 0.75
    middles = [(i - 2) * gap + 0.45 for i in range(5)]
    corner = [(-40.0, swing)]
    for i, x in enumerate(middles[:-1]):
        side = swing if i % 2 == 0 else -swing
        corner += [(x + gap / 2 - swing, side), (x + gap / 2 + swing, -side)]
    corner.append((40.0, swing))
    bend = np.array(corner)

    def track(x, lift=0.0, up=None):
        """Where the line is at this x: on the map it only zigzags, standing it also climbs and drops."""
        x = np.broadcast_to(np.asarray(x, float), (s.n,))
        soft = np.mean([np.interp(x + d, *bend.T) for d in np.linspace(-0.35, 0.35, 7)], 0)
        wave = (1 - np.cos(2 * np.pi * (x - middles[0]) / gap)) * np.clip((x + 14) / 4, 0, 1) * np.clip((15 - x) / 4, 0, 1)
        return np.stack([x, (rise if up is None else up) * (0.35 + 0.72 * wave) + lift, soft], -1)

    # the train waits before the first stop, rides to the end of the line, and the next one pulls in
    ride = keys(t, (0, -11.3), (0.20, -11.3), (0.34, -8.6), (0.76, 11.5), (0.88, 15.5), (0.9299, 15.5), ease=False)
    ride = np.where(t >= 0.93, -15.5 + 4.2 * smooth((t - 0.93) / 0.07), ride)
    ride = np.where((t > 0.2) & (t < 0.88), np.convolve(np.pad(ride, 6, mode="edge"), np.ones(13) / 13, "valid"), ride)
    follow = np.clip(ride, -11.3, 9.5)
    one = np.ones(s.n)
    chase = track(follow - 5.2, 2.35, one)
    ahead = track(follow + 1.5, 0.3, one)
    for v, heavy in ((chase, 15), (ahead, 9)):  # a camera has weight: it cuts the corners of the ride
        for axis in (1, 2):
            v[:, axis] = np.convolve(np.pad(v[:, axis], heavy // 2, mode="edge"), np.ones(heavy) / heavy, "valid")
    near = keys(t, (0, 0), (0.17, 0), (0.33, 1), (0.74, 1), (0.90, 0), (1, 0))[:, None]
    high, down = np.array([0, 30.0, 0.35]), np.array([0, 0, 0.05])
    s.camera(high * (1 - near) + chase * near, down * (1 - near) + ahead * near, fov=46 + 30 * near[:, 0], centre=(600, 215))

    for k in range(-14, 15, 2):
        s.line([(k, -0.02, -7), (k, -0.02, 7)], None, s.tone(0.10), 1)
    # the line itself, farthest first as seen from the ride
    half, step = 0.2, 0.55
    along = np.arange(-15.4, 15.4, step)[::-1]
    for i, x in enumerate(along):
        a, b = track(x), track(x + step)
        if i % 2 == 0 and abs(x) < 13:
            foot = a * [1, 0, 1]
            s.path([s.flat(s.view(np.stack([foot, a], 1)))], s.tone(0.4), f' class="l" style="stroke-width:{2 * UNIT}"',
                   (rise > 0.02) & (s.view(np.stack([foot, a], 1))[..., 2].min(1) > 0.3), closed=False)
        quad = np.stack([a + [0, 0, half], b + [0, 0, half], b - [0, 0, half], a - [0, 0, half]], 1)
        over = np.einsum("ni,ni->n", np.cross(b - a, [0, 0, -1]), s.eye - a) > 0  # its underside is in the shade
        s.path([s.flat(s.view(quad))], [s.accent if up else mix(s.accent, s.page, 0.5) for up in over], "", s.view(quad)[..., 2].min(1) > 0.25)
    for x in middles[::-1]:
        for r, colour in ((0.42, s.ink), (0.24, s.page)):
            a = 2 * np.pi * (np.arange(12) + 0.5) / 12
            ring = track(x, 0.03)[:, None] + np.stack([r * np.cos(a), 0 * a, r * np.sin(a)], -1)
            s.path([s.flat(s.view(ring))], colour, ' class="n"', s.view(ring)[..., 2].min(1) > 0.25)

    def sign(i, show):
        """Lying on the map it is a label; standing by the line it is a board you fly past."""
        event, outcome = STOPS[i]
        way = -1 if i % 2 == 0 else 1
        small, big = 0.37, 0.72
        wide = max(layout(event, small)[1], layout(outcome, big)[1]) + 0.8
        flat = np.array([middles[i], 0, way * 2.15])
        reach = wide / 2 + 1.35
        stand = np.array([middles[i] + 0.4, 2.0, way * reach])
        spot = flat * (1 - rise[:, None]) + stand * rise[:, None]
        m = move(*spot.T) @ turn("y", -(78 if way < 0 else 102) * rise) @ turn("x", -90 * (1 - rise))
        first = i == 0
        plate, text = (s.accent, NIGHT) if first else (s.tone(0.17), s.ink)
        for x in (-wide * 0.32, wide * 0.32):
            s.sheet([(x - 0.05, -3.1, -0.02), (x + 0.05, -3.1, -0.02), (x + 0.05, -0.9, -0.02), (x - 0.05, -0.9, -0.02)], m, s.tone(0.5), ' class="n"', show=show & (rise > 0.25))
        s.sheet([(-wide / 2, -0.98, 0), (wide / 2, -0.98, 0), (wide / 2, 0.98, 0), (-wide / 2, 0.98, 0)], m, plate, ' class="n"', show=show)
        s.decal(event, small, m @ move(-wide / 2 + 0.4, 0.5, 0.01), text, show=show, anchor=0)
        s.decal(outcome, big, m @ move(-wide / 2 + 0.4, -0.3, 0.01), text, show=show, anchor=0)

    passed = [ride > x - 0.2 for x in middles]
    for i in range(4, -1, -1):
        sign(i, ~passed[i])
    for car in range(3, -1, -1)[::-1]:
        x = ride - car * 1.12
        a, b = track(x - 0.45, 0.06), track(x + 0.45, 0.06)
        d = b - a
        yaw, pitch = np.degrees(np.arctan2(-d[:, 2], d[:, 0])), np.degrees(np.arctan2(d[:, 1], np.hypot(d[:, 0], d[:, 2])))
        m = move(*((a + b) / 2).T) @ turn("y", yaw) @ turn("z", pitch)
        s.box(1.02, 0.62, 0.52, m, s.tone(0.72), s.tone(0.86), s.ink, lit=False)
        for z in (-0.262, 0.262):
            s.sheet([(-0.4, 0.28, z), (0.4, 0.28, z), (0.4, 0.5, z), (-0.4, 0.5, z)][:: 1 if z > 0 else -1], m, s.tone(0.15), ' class="n"', one_sided=True)
        for x in (-0.512, 0.512):
            s.sheet([(x, 0.26, -0.18), (x, 0.26, 0.18), (x, 0.52, 0.18), (x, 0.52, -0.18)][:: 1 if x < 0 else -1], m, s.tone(0.15), ' class="n"', one_sided=True)
    for i in range(4, -1, -1):
        sign(i, passed[i])
    s.decal("ACHIEVEMENTS", 0.5, move(-12.35, -0.01, 2.15) @ turn("x", -90), s.ink, anchor=0, two_sided=True)
    return s
