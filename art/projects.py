"""One idea per project, drawn with as little as possible."""
import numpy as np
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.geometry import box as rect
from shapely.ops import voronoi_diagram

from engine import *

W, H, CROP = 1200, 552, CARD


def gon(n, r, spin=0.5):
    a = 2 * np.pi * (np.arange(n) + spin) / n
    return np.c_[r * np.cos(a), r * np.sin(a)]


def gatisaarth(theme):
    """Inside a bending tunnel. The satellites are gone; the marker holds on, even up the wall and over the ceiling."""
    s = Scene(theme, W, H, frames=120, seconds=12, title="GatiSaarth: navigation that keeps going when GPS drops", still_at=20, crop=CROP)
    t, rings, far = s.t, 30, 15.0
    s.poster("dim")
    bend = np.c_[430 * np.sin(2 * np.pi * t), -40 + 110 * np.sin(4 * np.pi * t + 1)]
    screw = np.radians(150) * np.sin(2 * np.pi * t + 0.9)  # the far end rolls, the near end stays level

    def at(x, y, z):
        """A point of the tunnel wall; the road swings away with the square of the distance."""
        k = 1 / z
        reach = np.minimum(z / far, 1) ** 1.2
        roll = screw * np.clip((z - 2.2) / far, 0, 1) ** 0.9
        x, y = x * np.cos(roll) - y * np.sin(roll), x * np.sin(roll) + y * np.cos(roll)
        return np.stack([600 + bend[:, 0] * reach + x * k, 228 + bend[:, 1] * reach + y * k], -1)

    arch = [(-430, 230), (-430, -60), (-300, -215), (-110, -290), (110, -290), (300, -215), (430, -60), (430, 230)]
    order = sorted(range(rings), key=lambda i: -(i + 0.5) / rings)
    for i in order:
        phase = (t * 6 + i / rings) % 1
        z = far + (0.55 - far) * phase
        fresh = np.r_[False, np.diff(phase) < 0]
        loop = np.stack([at(x, y, z) for x, y in arch], 1)
        alive = ~np.roll(fresh, -1)
        lit = np.clip(2.6 / z, 0.16, 1)
        s.path([loop], [s.tone(v) for v in lit], f' class="l" style="stroke-width:{4 if i % 5 == 0 else 2}"', alive)
        if i % 2 == 0:
            z2 = z + 0.45
            dash = np.stack([at(-7, 230, z), at(7, 230, z), at(7, 230, z2), at(-7, 230, z2)], 1)
            s.path([dash], [s.tone(min(1, v * 1.4)) for v in lit], "", alive)
    s.shut()
    # the marker drives one full turn around the tunnel, close enough to leave the frame at the top
    ride = lambda when: 2 * np.pi * smooth(((when % 1) - 0.36) / 0.40)
    z = 2.1 - 0.62 * np.sin(ride(t) / 2) ** 2

    def wall(angle, lift, depth):
        return at(410 * lift * np.sin(angle), np.where(np.cos(angle) > 0, 226, 285) * lift * np.cos(angle), depth)

    trail = [wall(ride(t - 0.007 * k), 0.98, np.maximum(z - 0.05 - 0.05 * k, 0.9)) for k in range(11)]
    s.path([np.stack(trail, 1)], s.accent, ' class="l" style="stroke-width:7;stroke-linecap:round;opacity:.45"', closed=False)
    nose, notch = wall(ride(t), 0.90, z + 0.95), wall(ride(t), 0.86, z + 0.12)
    for side, tint in ((-1, 1.0), (1, 0.72)):
        s.path([np.stack([nose, wall(ride(t) + 0.25 * side, 1.0, z - 0.12), notch], 1)], mix(NIGHT, s.accent, tint))
    s.name("GATISAARTH", "KEEPS NAVIGATING WHEN GPS DROPS")
    return s


def hevy(theme):
    """Two slow reps, then the barbell is thrown deep into the picture and comes back through the frame."""
    s = Scene(theme, W, H, frames=130, seconds=11, title="HEVY: the free gym tracker", still_at=6, crop=CROP)
    t = s.t
    s.slack = 2.6
    s.light = np.array([0.62, 0.55, 0.56])
    a = 2 * np.pi * t
    slam = np.where(t > 0.70, np.exp(-(t - 0.70) / 0.035), 0) * np.sin((t - 0.70) * 190)
    s.poster("accent", kick=np.c_[9 * slam, -16 * slam])
    s.shut()
    s.page, s.ink = NIGHT, "#ffffff"  # steel looks the same in both themes
    swing = 0.75 * np.sin(a) * keys(t, (0, 1), (0.48, 1), (0.64, 0.2), (0.84, 0.2), (1, 1))
    s.camera(np.c_[13.6 * np.sin(swing), 1.2 + 1.6 * np.sin(a + 1), 13.6 * np.cos(swing)], [0, 0.1, 0], fov=62, centre=(600, 228))
    near = keys(t, (0, 0), (0.45, 0), (0.58, -9), (0.63, -9), (0.70, 4.6), (0.84, 4.0), (0.94, 0), (1, 0))
    spin = 360 * smooth((t - 0.46) / 0.24)
    rep = 0.45 * np.sin(4 * a) * smooth(t / 0.08) * smooth((0.47 - t) / 0.08) + 0.35 * slam
    whole = move(x=near * np.sin(swing), y=0.1 + rep, z=near * np.cos(swing)) @ turn("y", 2 * spin) @ turn("z", spin)
    side_on = lambda x: whole @ move(x=x) @ turn("y", 90) @ turn("z", 180 * t)
    plates = [(1.60, 0.30, 1.66), (2.03, 0.30, 1.66), (2.45, 0.22, 1.2), (2.86, 0.26, 0.34)]

    def disc(x, depth, radius, gold, show):
        n = 24 if radius > 1 else 12
        tone = s.tone(1 if gold else 0.8)
        s.prism([Polygon(gon(n, radius))], depth, side_on(x + depth / 2), tone, tone if gold else s.tone(0.62), back=tone, show=show)
        if not gold:  # a recess and a hub on both faces
            for face, flip in ((0.004, 0), (-depth - 0.004, 180)):
                at = side_on(x + depth / 2) @ move(z=face) @ turn("y", flip)
                for size, k in ((0.78, 0.55), (0.30, 0.98)):
                    s.sheet(np.c_[gon(n, radius * size), np.zeros(n)], at, s.tone(k), lit=True, one_sided=True, show=show)

    # everything sits on one axle: paint from the far end to the near end, whichever that is right now
    eye = np.einsum("nij,nj->ni", np.linalg.inv(whole), np.c_[s.eye, np.ones(s.n)])[:, 0]
    for way in (1, -1):
        show = eye * way > (0 if way > 0 else -1e-9)
        for x, depth, radius in plates[::-1]:
            disc(-way * x, depth, radius, radius < 1, show)
        s.prism([Polygon(gon(8, 0.085))], 2.8, side_on(1.4), s.tone(0.8), s.tone(0.8), show=show)
        for x, depth, radius in plates:
            disc(way * x, depth, radius, radius < 1, show)
    s.name("HEVY", "GYM TRACKER. NO ADS. WORKS OFFLINE.")
    return s


def token_optimizer(theme):
    """A file with a very long tail of tokens. The tail snaps shut."""
    s = Scene(theme, W, H, frames=100, seconds=8, title="Token Optimizer: up to 70% fewer tokens", still_at=8, crop=CROP)
    t, layers = s.t, 60
    s.poster("dim")
    s.shut()
    x, y, w, h, fold = 640, 26, 246, 312, 58
    s.shape("page", polygon([(x, y), (x + w - fold, y), (x + w, y + fold), (x + w, y + h), (x, y + h)]))
    vanish = orbit(t, (215, 200), (60, 150), 0.1)
    squeeze = keys(t, (0, 1), (0.34, 1), (0.40, 1.06), (0.80, 1.06), (0.90, 1), (1, 1))
    shut = np.where(t < 0.62, back_out((t - 0.38) / 0.16, 1.4) * 0.7, 0.7 * (1 - smooth((t - 0.74) / 0.16)))
    tail = squeeze * (1 - shut)
    seen = [0.8 * k / layers * tail for k in range(layers)]  # length on screen, so 70% shorter looks 70% shorter
    depths = [v / (1 - v) for v in seen]
    tones = [s.tone(0.85 * (1 - k / layers) ** 1.1 + 0.08) for k in range(layers)]
    wring = 200 * np.exp(-(((t - 0.36) / 0.09) ** 2)) + 40 * np.sin(2 * np.pi * t)
    twist = [wring * (k / layers) ** 1.4 for k in range(layers)]
    s.echo("page", depths[1:], vanish, tones[1:], twist[1:], about=(x + w / 2, y + h / 2))
    small = (t > 0.45) & (t < 0.80)
    front = [s.accent if v else s.ink for v in small]
    s.raw(f'<use href="#page" color="{front[s.still_at]}" style="fill:currentColor">'
          + s.animate("color", lambda k: front[k], np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in front], float), np.ones(s.n, bool), 5) + "</use>")
    for text, on, colour in (("PDF", ~small, s.page), ("MD", small, "#0d1117")):
        d = flat_path(text, (x + w / 2) * UNIT, (y + h - 34) * UNIT, 54 * UNIT, "middle")
        marks = [k for k in range(s.n - 1) if k == 0 or on[k] != on[k - 1]]
        vis = ";".join("visible" if on[k] else "hidden" for k in marks)
        s.raw(f'<path d="{d}" color="{colour}" fill-rule="evenodd" visibility="{"visible" if on[s.still_at] else "hidden"}"><animate attributeName="visibility" '
              f'dur="{s.seconds}s" repeatCount="indefinite" calcMode="discrete" keyTimes="{s.times(marks)}" values="{vis}"/></path>')
    s.name("TOKEN OPTIMIZER", "UP TO 70% FEWER TOKENS, IN YOUR BROWSER")
    return s


def airdrop(theme):
    """A phone, a PC, the air between them."""
    s = Scene(theme, W, H, frames=90, seconds=9, title="AirDrop for Windows: iPhone to PC over your own Wi-Fi", still_at=22, crop=CROP)
    t = s.t
    s.slack = 2
    a = 2 * np.pi * t
    s.camera(np.c_[1.0 + 3.2 * np.sin(a), 3.0 + 1.1 * np.cos(a), np.full(s.n, 9.9)], [0.2, 1.0, 0], fov=78, centre=(600, 262))
    s.poster("accent")
    ripple = [np.c_[r * np.cos(b), 0 * b, r * np.sin(b)] for r in (1.0,) for b in [2 * np.pi * np.arange(40) / 40]][0]
    phone_at = np.array([-2.5, 0, 0.6])
    for i in range(7):
        grow = (t * 2 + i / 7) % 1
        ring = phone_at + ripple[None] * (0.5 + 8.2 * grow)[:, None, None]
        alive = ~np.roll(np.r_[False, np.diff(grow) < 0], -1)
        s.path([s.project(ring)], [s.tone(0.85 * (1 - g) ** 1.1 + 0.03) for g in grow], ' class="l" style="stroke-width:2.4"', alive)

    s.shut()
    lit_screen = mix(NIGHT, "#ffffff", 0.14) if theme == "dark" else "#ffffff"

    def slab(cx, cz, yaw, w, h, d, r, inset):
        m = move(cx, h / 2 + 0.05, cz) @ turn("y", yaw)
        plate = rect(-w / 2 + r, -h / 2 + r, w / 2 - r, h / 2 - r).buffer(r, quad_segs=3)
        s.prism([plate], d, m, NIGHT, mix(s.accent, NIGHT, 0.7), lit=False)
        s.prism([plate.buffer(-inset, quad_segs=3)], 0, m @ move(z=0.004), lit_screen, lit_screen, lit=False)

    slab(2.1, -0.5, -20, 3.9, 2.4, 0.16, 0.14, 0.11)
    slab(-2.5, 0.6, 24, 1.28, 2.6, 0.17, 0.2, 0.08)
    # files leave one screen, tumble over and dive into the other
    for i in range(5):
        lap = (t * 2 + i / 5) % 1
        go = smooth(lap / 0.94)
        hop = np.sin(np.pi * go)
        spot = move(-2.3 + 4.3 * go, 1.4 + (1.75 + 0.3 * (i % 3)) * hop, 1.0 - 1.1 * go + 1.7 * hop * np.sin(i * 2.4))
        card = spot @ turn("y", 24 - 44 * go + 360 * go * (i % 2)) @ turn("x", 360 * go) @ turn("z", 200 * go * (i % 3 - 1)) @ scale(np.clip(hop * 4, 0.02, 1))
        paint = s.theme[1]  # they have to show on the window and on the page around it
        s.prism([rect(-0.36, -0.46, 0.36, 0.46)], 0.05, card, paint, mix(s.accent, NIGHT, 0.5), back=mix(paint, "#8b949e", 0.35), show=(go > 0.004) & (go < 0.996), lit=False)
    s.name("AIRDROP FOR WINDOWS", "IPHONE TO PC OVER YOUR OWN WI-FI")
    return s


def nagarflow(theme):
    """Sixty-five zones. Demand moves through the city and the next peak is marked before it lands."""
    s = Scene(theme, W, H, frames=72, seconds=12, title="NagarFlow: civic demand, 48 hours early", still_at=20, crop=CROP)
    t = s.t
    s.slack = 2.2
    s.poster("ink", open_top=True)
    a = 2 * np.pi * t
    s.camera(np.c_[11.5 + 6.5 * np.sin(a), 6.4 + 3.0 * np.cos(a), 13.0 + 2.5 * np.cos(a)], [0.4, 0.9, 0.6], fov=50, centre=(600, 262))
    cols, rows, step, half = 13, 5, 1.45, 0.42
    peak = {(9, 1): (0.18, 6.0), (3, 3): (0.52, 4.3), (7, 2): (0.82, 3.6)}  # when, how high
    for c in range(cols):
        for r in range(rows):
            x, z = (c - cols // 2) * step, (r - rows // 2) * step
            wave = 0.5 + 0.5 * np.sin(a * 2 - c * 0.62 + r * 0.9)
            swell = 0.5 + 0.5 * np.sin(a + c * 0.35 - r * 0.7)
            h = 0.15 + 2.7 * wave ** 2.2 * swell
            tone = np.array([s.tone(0.35 + 0.6 * v) for v in np.clip(h / 2.6, 0, 1)])
            if (c, r) in peak:
                when, high = peak[(c, r)]
                near = np.exp(-((((t - when + 0.5) % 1) - 0.5) / 0.09) ** 2)
                h = h * (1 - near) + high * near
                tone = [mix(q, s.accent, min(1, 1.6 * n)) for q, n in zip(tone, near)]
            foot = np.array([[x - half, 0, z + half], [x + half, 0, z + half], [x + half, 0, z - half], [x - half, 0, z - half]])
            lid = np.broadcast_to(foot, (s.n, 4, 3)).copy()
            lid[..., 1] = h[:, None]
            f, g = s.project(foot), s.project(lid)
            edge = f' style="stroke:{s.page};stroke-width:1.5"'
            for i, j, k in ((0, 1, 0.42), (1, 2, 0.66)):
                s.path([np.stack([f[:, i], f[:, j], g[:, j], g[:, i]], 1)], [mix(s.page, q, k) for q in tone] if (c, r) not in peak else [mix(mix(s.page, q, k), mix(NIGHT, s.accent, k + 0.2), min(1, 1.6 * v)) for q, v in zip(tone, near)], edge)
            s.path([g], list(tone), edge)
    s.shut()
    s.name("NAGARFLOW", "CIVIC DEMAND IN MUMBAI, 48 HOURS EARLY")
    return s


def grid(theme):
    """Manhattan from straight above: towers lean away from the camera, one cab threads the streets."""
    s = Scene(theme, W, H, frames=80, seconds=14, title="GRID: taxi demand forecasting for New York City", still_at=12, crop=CROP)
    t, levels, deep = s.t, 22, 0.85
    rng = np.random.default_rng(4)
    px, py, bw, bh = 236, 196, 136, 108
    towers = [(c * px + 50, r * py - 38, int(rng.integers(5, levels))) for c in range(-3, 9) for r in range(-2, 6)]
    s.poster("dim")
    vanish = orbit(t, (600, 230), (220, 130), 0.05)
    ground = 1 / (1 + deep)
    # streets run halfway between the blocks; the cab is on the ground, so it is painted before the towers
    sx, sy = (lambda c: c * px + 50 - (px - bw) / 2), (lambda r: r * py - 38 - (py - bh) / 2)
    route = np.array([(sx(-1), sy(2)), (sx(2), sy(2)), (sx(2), sy(1)), (sx(3), sy(1)), (sx(3), sy(2)), (sx(7), sy(2))], float)
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(route, axis=0).T))]

    def spot(back):
        d = np.clip(t * (along[-1] + 700) - back, 0, along[-1])
        return vanish * (1 - ground) + np.c_[np.interp(d, along, route[:, 0]), np.interp(d, along, route[:, 1])] * ground

    bank = s.transform("rotate", np.c_[13 * np.sin(2 * np.pi * t + 0.6), np.full((s.n, 2), (600 * UNIT, 230 * UNIT))], 0.05)
    zoom = 1.04 + 0.10 * np.sin(2 * np.pi * t - 1.2)
    slide = s.transform("translate", np.outer(1 - zoom, (600 * UNIT, 230 * UNIT)), 1)
    size = s.transform("scale", zoom[:, None], 0.002)
    s.raw(f"<g{bank[0]}>{bank[1]}<g{slide[0]}>{slide[1]}<g{size[0]}>{size[1]}")
    s.path([np.stack([spot(b) for b in np.linspace(0, 700, 24)], 1)], s.accent, ' class="l" style="stroke-width:20"', closed=False)
    for k in range(levels):
        for name, those in ((f"f{k}", [f for f in towers if f[2] > k]), (f"r{k}", [f for f in towers if f[2] == k])):
            s.shape(name, "".join(polygon([(x, y), (x + bw, y), (x + bw, y + bh), (x, y + bh)]) for x, y, _ in those) or "M0 0")
    for k in range(levels):
        depth, level = [deep * (1 - k / (levels - 1))], k / (levels - 1)
        s.echo(f"f{k}", depth, vanish, [s.tone(0.16 + 0.4 * level)], width=1.2)
        s.echo(f"r{k}", depth, vanish, [s.tone(0.22 + 0.74 * level ** 1.4)], fill="currentColor")
    s.raw("</g></g></g>")
    s.shut()
    # tonight's hot spots: two towers that grow out of the city and out of the frame
    s.raw(f"<g{bank[0]}>{bank[1]}<g{slide[0]}>{slide[1]}<g{size[0]}>{size[1]}")
    floors = 16
    for i, (col, line, when) in enumerate(((1, 1, 0.22), (3, 1, 0.70))):
        x, y = col * px + 50, line * py - 38
        s.shape(f"hot{i}", polygon([(x, y), (x + bw, y), (x + bw, y + bh), (x, y + bh)]))
        up = np.exp(-((((t - when + 0.5) % 1) - 0.5) / 0.14) ** 4)
        top = deep * 0.45 * (1 - up) - 0.12 * up
        rises = [ground_floor + (top - ground_floor) * (k / floors) for ground_floor in (deep,) for k in range(floors + 1)]
        roof = [mix(s.tone(0.6), s.accent, v) for v in up]
        s.echo(f"hot{i}", rises[:-1][::-1], vanish, [[mix(s.tone(0.3), s.accent, 0.9 * v * k / floors) for v in up] for k in range(floors)][::-1], width=1.4)
        s.echo(f"hot{i}", rises[-1:], vanish, [roof], fill="currentColor")
    s.raw("</g></g></g>")
    s.name("GRID", "NYC TAXI DEMAND, UP TO 24 HOURS AHEAD")
    return s


def crackmap(theme):
    """The road blows apart, hangs in the air and falls back together. One piece is the pothole."""
    s = Scene(theme, W, H, frames=100, seconds=9, title="CrackMap: road damage detection", still_at=42, crop=CROP)
    t, a = s.t, 2 * np.pi * s.t
    s.slack = 2.4
    s.poster("dim")
    s.shut()
    s.camera(np.c_[7.4 * np.sin(a), 10.6 + 2.0 * np.cos(a), 16.2 + 0.8 * np.cos(a)], [0, 0.5, 0.1], fov=64, centre=(600, 256))
    slab, rng = rect(-6.4, -2.3, 6.4, 2.3), np.random.default_rng(3)
    seeds = [(x + rng.uniform(-0.55, 0.55), y + rng.uniform(-0.4, 0.4)) for x in np.linspace(-5.4, 5.4, 6) for y in (-1.25, 1.25)] + [(0.2, 0.0)]
    cells = [c.intersection(slab).simplify(0.02) for c in voronoi_diagram(MultiPoint(seeds), envelope=slab.buffer(4)).geoms]
    target = min(cells, key=lambda c: c.centroid.distance(Point(0.2, 0)))
    for cell in sorted(cells, key=lambda c: (c is target, -c.centroid.y)):  # far pieces first, the pothole over all of them
        cx, cy = cell.centroid.coords[0]
        wait = np.hypot(cx, cy) * 0.016
        out = back_out((t - 0.14 - wait) / 0.20, 1.2) * (1 - smooth((t - 0.66 - wait) / 0.18))
        hot = cell is target
        lift = (2.9 if hot else rng.uniform(0.2, 3.0)) * out
        spin = [rng.uniform(-38, 38) for _ in range(3)] if not hot else (0, 0, 0)
        at = (move(cx * (1 + 0.08 * out), lift + 0.4 * hot, -cy * (1 + 0.9 * out)) @ turn("y", spin[1] * out) @ turn("x", spin[0] * out + (360 * smooth((t - 0.22) / 0.4) if hot else 0))
              @ turn("z", spin[2] * out) @ turn("x", -90))
        piece = Polygon([(x - cx, y - cy) for x, y in cell.exterior.coords])
        s.prism([piece], 0.55, at, s.accent if hot else s.tone(0.9), s.accent if hot else s.tone(0.55), back=s.accent if hot else s.tone(0.4))
        for x in np.arange(-5.7, 6, 1.9):
            dash = rect(x, -0.09, x + 1.0, 0.09).intersection(cell.buffer(-0.04))
            if not hot and dash.area > 0.03 and dash.geom_type == "Polygon":
                s.sheet([(px - cx, py - cy, 0.012) for px, py in list(dash.exterior.coords)[:-1]], at, s.page, one_sided=True)
    s.name("CRACKMAP", "FINDS POTHOLES IN DASHCAM VIDEO")
    return s


def nirogya(theme):
    """One case falls into still water; the surface shows how it spreads."""
    s = Scene(theme, W, H, frames=60, seconds=6, title="Nirogya: water-borne disease surveillance", still_at=20, crop=CROP)
    t = s.t
    s.slack = 1.8
    s.poster("ink", open_top=True)
    sway = 2 * np.pi * t
    s.camera(np.c_[1.6 * np.sin(sway), 5.0 + 0.9 * np.cos(sway), np.full(s.n, 11.5)], [0, 0.35, 0.8], fov=54, centre=(600, 286))
    for z in np.linspace(-7.5, 5.6, 30):
        xs = np.linspace(-0.6, 0.6, 66) * (11.5 - z)
        r = np.hypot(xs, z * 1.15 - 0.4)
        front = (t * 13)[:, None]
        ring = sum(np.exp(-((r - front + 13 * lap) / 3.2) ** 2) for lap in (-1, 0, 1)) * np.exp(-r / 5.5)
        y = 3.3 * ring * np.cos(2.1 * (r - front))
        pts = np.stack([np.broadcast_to(xs, y.shape), y, np.full(y.shape, z)], -1)
        skirt = np.broadcast_to([[xs[-1], -3.0, z], [xs[0], -3.0, z]], (s.n, 2, 3))  # hides the lines behind
        near = (z + 7.5) / 13.1
        s.path([s.flat(s.view(np.concatenate([pts, skirt], 1)))], s.tone(0.22 + 0.78 * near ** 1.3), f' style="fill:{s.page};stroke-width:{2 + 2 * near:.1f}"')
    s.shut()
    dot = lambda spot, size, show: s.path([s.project(spot[:, None]) + gon(16, 1)[None] * size[:, None, None]], s.accent, "", show)
    fall = np.clip((t - 0.60) / 0.38, 0, 1)
    dot(np.c_[0 * t, 6.0 * (1 - fall ** 2), 0 * t + 0.35], 15 * np.clip(fall * 6, 0, 1), (t > 0.58) & (t < 0.985))
    for i, (side, speed, size) in enumerate(((-1.5, 18.5, 9), (1.1, 20.5, 12), (-0.4, 22.5, 8), (2.4, 17.0, 7), (-2.7, 16.0, 6))):
        air = t * 6 / 2.2  # the splash is over after two seconds
        dot(np.c_[side * air * 1.6, speed * air - 15.5 * air ** 2, 0.35 + 0.5 * np.sin(i) + 0 * t], size * np.clip(6 * (1 - air), 0, 1), (air > 0.02) & (air < 0.9))
    s.name("NIROGYA", "EARLY WARNING FOR WATER-BORNE DISEASE")
    return s


def mafia(theme):
    """A role card. Everyone looks the same from behind."""
    s = Scene(theme, 400, 348, frames=72, seconds=7, title="MAFIA", still_at=8)
    t = s.t
    s.camera([0, 0.35, 6.2], [0, -0.28, 0], fov=46)
    spin = 180 * (smooth((t - 0.12) / 0.26) + smooth((t - 0.62) / 0.26))
    m = move(y=0.12 * np.sin(4 * np.pi * t)) @ turn("x", 8 * np.sin(2 * np.pi * t)) @ turn("y", spin + 14 * np.sin(2 * np.pi * t))
    card = rect(-0.95, -1.4, 0.95, 1.4).buffer(0.16, quad_segs=2)
    s.prism([card], 0.09, m, s.tone(0.96), s.tone(0.6), back=s.accent)
    s.decal("?", 1.25, m @ move(z=0.006), s.page)
    s.decal("M", 1.25, m @ move(z=-0.096) @ turn("y", 180), "#0d1117")
    s.name("MAFIA", cap=30, y=342, middle=True)
    return s


def imposter(theme):
    """Sixteen players turn together. Fifteen of them."""
    s = Scene(theme, 400, 348, frames=72, seconds=7, title="Imposter", still_at=0)
    t = s.t
    s.camera(np.c_[0.8 * np.sin(2 * np.pi * t), 0.2 + 0 * t, np.full(s.n, 7.4)], [0, -0.32, 0], fov=44)
    for r in range(4):
        for c in range(4):
            odd = (r, c) == (2, 1)
            wave = (r + c) * 0.02
            go = smooth((t - 0.10 - wave) / 0.3) + smooth((t - 0.56 - wave) / 0.3)
            m = move((c - 1.5) * 1.08, (1.5 - r) * 1.08, 0) @ (turn("x", -180 * go) if odd else turn("y", 180 * go))
            s.prism([rect(-0.4, -0.4, 0.4, 0.4)], 0.16, m @ move(z=0.08), *([s.accent] * 2 if odd else [s.tone(0.95), s.tone(0.6)]), back=s.accent if odd else s.tone(0.95))
    s.name("IMPOSTER", cap=30, y=342, middle=True)
    return s


def brain_glitch(theme):
    """Squares that refuse to agree on which way they turn."""
    s = Scene(theme, 400, 348, frames=72, seconds=9, title="Brain Glitch", still_at=12)
    t, layers = s.t, 26
    s.shape("q", polygon([(112, 70), (288, 70), (288, 246), (112, 246)]))
    vanish = orbit(t, (200, 158), (52, 44))
    twist = [90 * smooth((t * 1.0 - 0.1 - k * 0.012) / 0.45) + 0 * t + 26 * np.sin(2 * np.pi * (t - k / layers)) * (k / layers) for k in range(layers)]
    depths = [(k / layers) ** 1.2 * 6 for k in range(layers)]
    tones = [s.tone(0.95 - 0.55 * k / layers) for k in range(layers - 1)] + [s.accent]
    s.echo("q", depths[:-1], vanish, tones[:-1], twist[:-1], about=(200, 158), width=1.5, fill="none")
    s.name("BRAIN GLITCH", cap=30, y=342, middle=True)
    return s
