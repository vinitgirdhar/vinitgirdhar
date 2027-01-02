"""A small 3D engine that bakes camera moves into plain animated SVG.

GitHub strips scripts and most CSS from a README, but an <img> of an SVG may animate itself. So every
face is projected here, once per keyframe, and written out as an SMIL animation of its outline.
World space: x right, y up, z towards the viewer.
"""
import math
import re

import numpy as np

from block import layout

# Two themes, one drawing: every tone is a step from the page towards the ink. The accent is the yellow
# of Mumbai's black-and-yellow taxis, and each scene gets to use it once.
THEMES = {"dark": ("#0d1117", "#ffffff", "#f7c325"), "light": ("#ffffff", "#0d1117", "#f2b100")}
UNIT = 2  # drawing units per layout pixel, so that whole numbers are precise enough
NEAR = 0.15
NIGHT = "#0d1117"


def _rgb(c):
    return np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float)


def mix(a, b, t):
    t = min(1.0, max(0.0, t))
    return "#" + "".join(f"{round(v):02x}" for v in _rgb(a) * (1 - t) + _rgb(b) * t)


def cycle(frames):
    """Loop time 0..1 for each keyframe; the last keyframe repeats the first."""
    return np.arange(frames + 1) / frames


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


class Scene:
    def __init__(self, theme, width, height, frames=48, seconds=10, title="", still_at=0):
        self.page, self.ink, self.accent = self.theme = THEMES[theme]
        self.w, self.h = width, height
        self.t, self.n, self.seconds, self.title = cycle(frames), frames + 1, seconds, title
        self.body, self.css, self.defs = [], [], []
        self.light = np.array([0.3, 0.55, 0.95]) / np.linalg.norm([0.3, 0.55, 0.95])
        self.still_at = still_at
        self.slack = 1.3  # how far, in drawing units, a point may stray between keyframes
        self.camera([0, 0, 10], [0, 0, 0])

    def tone(self, k):
        """0 is the page, 1 is full ink."""
        return mix(self.page, self.ink, k)

    def camera(self, eye, target, fov=50, centre=None):
        eye = np.broadcast_to(np.asarray(eye, float), (self.n, 3))
        target = np.broadcast_to(np.asarray(target, float), (self.n, 3))
        fwd = target - eye
        fwd = fwd / np.linalg.norm(fwd, axis=1, keepdims=True)
        up = np.broadcast_to([0.0, 1.0, 0.0], (self.n, 3)).copy()
        up[np.abs(fwd[:, 1]) > 0.999] = [0, 0, -1]
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right, axis=1, keepdims=True)
        self.eye, self.basis = eye, np.stack([right, np.cross(right, fwd), fwd], axis=1)
        self.focal = self.w / 2 / np.tan(np.radians(np.broadcast_to(np.asarray(fov, float), (self.n,))) / 2)
        self.centre = centre or (self.w / 2, self.h / 2)

    def view(self, pts):
        """World points (n, k, 3) to camera space (right, up, depth)."""
        return np.einsum("nij,nkj->nki", self.basis, pts - self.eye[:, None])

    def flat(self, v):
        z = np.maximum(v[..., 2], NEAR)
        f = self.focal[:, None]
        return np.stack([self.centre[0] + v[..., 0] / z * f, self.centre[1] - v[..., 1] / z * f], -1)

    def project(self, pts):
        return self.flat(self.view(self.spread(pts)))

    def spread(self, pts):
        pts = np.asarray(pts, float)
        return np.broadcast_to(pts, (self.n, *pts.shape[-2:]))

    def place(self, pts, matrix):
        pts = np.asarray(pts, float)
        m = np.broadcast_to(matrix, (self.n, 4, 4)) if matrix is not None else eye4(self.n)
        return np.einsum("nij,kj->nki", m, np.c_[pts, np.ones(len(pts))])[..., :3]

    # ---- writing -------------------------------------------------------------------------------

    @staticmethod
    def _d(loops, closed=True):
        out = []
        for p in loops:
            steps = np.diff(p, axis=0)
            out.append(f"M{p[0][0]} {p[0][1]}l" + " ".join(f"{a} {b}" for a, b in steps) + "z" * closed)
        return "".join(out).replace(" -", "-")

    def path(self, loops, colours, extra="", show=None, closed=True):
        """loops: list of (n, k, 2) arrays. colours: one colour, or one per keyframe."""
        loops = [np.clip(np.rint(loop * UNIT), -30000, 30000).astype(int) for loop in loops]
        pts = np.concatenate(loops, 1)
        low, high = pts.min(1), pts.max(1)
        inside = (high >= 0).all(1) & (low <= [self.w * UNIT, self.h * UNIT]).all(1)
        inside |= np.roll(inside, -1)
        if not inside.all():
            show = inside if show is None else inside & show
        used = np.ones(self.n, bool)
        if show is not None:
            show = np.array(show, bool)
            show[-1] = show[0]
            if not show.any():
                return
            used = show | np.roll(show, 1)
            used[0] = show[0]
            used[-1] = show[-2]
        write = lambda i: self._d([loop[i] for loop in loops], closed)
        i = self.still_at
        anim = self.animate("d", write, np.concatenate([loop.reshape(self.n, -1) for loop in loops], 1), used, self.slack)
        if isinstance(colours, str):
            colours = [colours] * self.n
        anim += self.animate("color", lambda k: colours[k], np.array([_rgb(c) for c in colours]), used, 5)
        if show is not None and not show.all():
            on = ["visible" if x else "hidden" for x in show]
            marks = [k for k in range(self.n - 1) if k == 0 or on[k] != on[k - 1]]
            anim += (f'<animate attributeName="visibility" dur="{self.seconds}s" repeatCount="indefinite" calcMode="discrete" '
                     f'keyTimes="{self.times(marks)}" values="{";".join(on[k] for k in marks)}"/>')
            extra += f' visibility="{on[i]}"'
        self.body.append((f'<path d="{write(i)}" color="{colours[i]}"{extra}', anim, "</path>"))

    def times(self, marks):
        return ";".join(f"{k / (self.n - 1):.4f}".rstrip("0").rstrip(".") for k in marks)

    def animate(self, name, write, numbers, used, slack):
        """Keep only the keyframes that a straight line between their neighbours would miss."""
        live = np.flatnonzero(used)
        keep = {live[0], live[-1]}
        spans = [(0, len(live) - 1)]
        while spans:
            a, b = spans.pop()
            if b - a < 2:
                continue
            ks = live[a + 1:b]
            f = ((ks - live[a]) / (live[b] - live[a]))[:, None]
            off = np.abs(numbers[ks] - numbers[live[a]] * (1 - f) - numbers[live[b]] * f).max(1)
            worst = int(off.argmax())
            if off[worst] > slack:
                mid = a + 1 + worst
                keep.add(live[mid])
                spans += [(a, mid), (mid, b)]
        marks = sorted(int(k) for k in keep)
        if all(np.array_equal(numbers[k], numbers[marks[0]]) for k in marks):
            return ""
        vals = [write(k) for k in marks]
        if marks[0] != 0:
            marks, vals = [0] + marks, [vals[0]] + vals
        if marks[-1] != self.n - 1:
            marks, vals = marks + [self.n - 1], vals + [vals[-1]]
        return (f'<animate attributeName="{name}" dur="{self.seconds}s" repeatCount="indefinite" '
                f'keyTimes="{self.times(marks)}" values="{";".join(vals)}"/>')

    def raw(self, markup):
        self.body.append((markup, "", None))

    def svg(self):
        """The moving drawing, plus one frame of it that takes over when reduced motion is asked for."""
        def draw(still):
            out = []
            for head, anim, tail in self.body:
                if tail is None:
                    out.append(re.sub(r"<animate.*?/>", "", head) if still else head)
                else:
                    out.append(head + "/>" if still or not anim else head + ">" + anim + tail)
            return "".join(out)

        css = ("path{fill:currentColor;stroke:currentColor;stroke-width:1;stroke-linejoin:round}.l{fill:none}.n{stroke:none}"
               ".s{display:none}@media(prefers-reduced-motion:reduce){.m{display:none}.s{display:inline}*{animation-play-state:paused!important}}")
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w * UNIT} {self.h * UNIT}" role="img">'
                f"<title>{self.title}</title><style>{css}{''.join(self.css)}</style><defs>{''.join(self.defs)}</defs>"
                f'<g class="m">{draw(False)}</g><g class="s">{draw(True)}</g></svg>')

    # ---- layers --------------------------------------------------------------------------------

    def echo(self, shape, depths, vanish, tones, twist=None, focus=1.0, about=None, fill=None, width=1.0):
        """The same flat shape repeated away from the viewer, in exact one-point perspective.

        The picture plane stays parallel to the shape, so a layer is only ever scaled and shifted: the
        nearest one never distorts, and moving the vanishing point swings everything behind it.
        vanish: (n, 2). tones: per layer, a colour or one per keyframe. twist: degrees, (layers, n).
        """
        # lines stay at half a layout pixel: a hairline on sharp screens, and by far the fastest to paint
        about = about or (self.w / 2, self.h / 2)
        shapes = [shape] * len(depths) if isinstance(shape, str) else shape
        for k, z in reversed(list(enumerate(depths))):
            z = np.broadcast_to(np.asarray(z, float), (self.n,))
            size = focus / (focus + z)
            shift = vanish * (1 - size)[:, None] * UNIT
            moves = self.transform("translate", np.rint(shift * 10) / 10, 0.4)
            sizes = self.transform("scale", np.round(size, 4)[:, None], 0.0004)
            turns = ""
            if twist is not None:
                angle = np.asarray(twist[k], float)
                turns = self.transform("rotate", np.c_[np.round(angle, 2), np.full((self.n, 2), np.array(about) * UNIT)], 0.05)
            colour = tones[k] if isinstance(tones[k], str) else tones[k][self.still_at]
            hue = "" if isinstance(tones[k], str) else self.animate(
                "color", lambda i: tones[k][i], np.array([_rgb(c) for c in tones[k]]), np.ones(self.n, bool), 6)
            style = f' style="fill:{fill or self.page};stroke-width:{width * 0.68 * UNIT / size[self.still_at]:.2f}"'
            self.raw(f'<g{moves[0]}>{moves[1]}<g{sizes[0]}>{sizes[1]}<use href="#{shapes[k]}" color="{colour}"{style}{turns[0] if turns else ""}>'
                     f'{turns[1] if turns else ""}{hue}</use></g></g>')

    def transform(self, kind, rows, slack):
        """An attribute holding the first value, and the animation for the rest."""
        write = lambda i: " ".join(f"{v:.4f}".rstrip("0").rstrip(".") for v in rows[i])
        moving = self.animate(kind, write, rows, np.ones(self.n, bool), slack)
        moving = moving.replace(f'<animate attributeName="{kind}"', f'<animateTransform attributeName="transform" type="{kind}"')
        return f' transform="{kind}({write(self.still_at)})"', moving

    def shape(self, name, d):
        self.defs.append(f'<path id="{name}" d="{d}" fill-rule="evenodd" style="fill:inherit;stroke-width:inherit"/>')

    def poster(self, kind, box):
        """A flat coloured window. What follows is cut to it until shut(); after that, things may hang out of the frame.

        kind: dim, ink or accent. It also becomes the palette. box: x, y, width, height.
        """
        page, ink, accent = self.theme
        self.page, self.ink = {"dim": (mix(page, ink, 0.08), ink), "ink": (ink, page), "accent": (accent, NIGHT)}[kind]
        x, y, w, h = box
        frame = polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])
        self.defs.append(f'<clipPath id="cut"><path d="{frame}"/></clipPath>')
        self.raw(f'<path class="n" d="{frame}" color="{self.page}"/><g clip-path="url(#cut)">')

    def shut(self):
        self.raw("</g>")

    def melt(self, floor, sides=50, top=40, soft=60):
        """Let the picture dissolve into the page at its edges; nothing shows below floor."""
        l, r, h = 0, self.w, self.h
        # cut first: a sliver under the page-coloured edge would still glint on the last row of pixels
        self.defs.append(f'<clipPath id="cut"><path d="M{l * UNIT + 2} 2H{r * UNIT - 2}V{min(floor, h) * UNIT - 2}H{l * UNIT + 2}z"/></clipPath>')
        self.body.insert(0, ('<g clip-path="url(#cut)">', "", None))
        self.raw("</g>")
        for key, box, line in (("b", (l, floor - soft, r, h - floor + soft + 9), (0, floor - soft, 0, floor)), ("t", (l, 0, r, top), (0, top, 0, 0)),
                               ("l", (l, 0, sides, h), (l + sides, 0, l, 0)), ("r", (r - sides, 0, sides, h), (r - sides, 0, r, 0))):
            x1, y1, x2, y2 = (v * UNIT for v in line)
            x, y, bw, bh = (v * UNIT for v in box)
            self.defs.append(f'<linearGradient id="m{key}" gradientUnits="userSpaceOnUse" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}">'
                             f'<stop stop-color="{self.page}" stop-opacity="0"/><stop offset="1" stop-color="{self.page}"/></linearGradient>')
            self.raw(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" fill="url(#m{key})"/>')

    # ---- solids --------------------------------------------------------------------------------

    def shade(self, colour, normals, ambient=0.42):
        lit = ambient + (1 - ambient) * np.clip(normals @ self.light, 0, 1)
        lit = np.round(lit * 12) / 12
        return [mix(self.page, colour, k) for k in lit]

    def face(self, loops3, normal_pts, colour, extra="", lit=True, show=None, two_sided=False):
        """One flat face: loops3 is a list of (n, k, 3) outlines, holes included, all in one plane."""
        a, b, c = (normal_pts[:, i] for i in range(3))
        normal = np.cross(b - a, c - a)
        size = np.linalg.norm(normal, axis=1, keepdims=True)
        normal = normal / np.where(size == 0, 1, size)
        facing = np.einsum("ni,ni->n", normal, self.eye - a)
        views = [self.view(p) for p in loops3]
        hidden = np.min([v[..., 2].max(1) for v in views], 0) < NEAR
        flat = [self.flat(v) for v in views]
        if hidden.all():
            return
        if not two_sided:
            seen = facing + np.roll(facing, -1) > 0  # judged halfway to the next keyframe
            seen[-1] = seen[0]
            show = seen if show is None else seen & show
        for f in flat:
            f[hidden] = f[hidden].mean(1, keepdims=True)
        self.path(flat, self.shade(colour, normal) if lit else colour, extra, show)

    def prism(self, polys, depth, matrix, front, side, back=None, extra="", show=None, lit=True):
        """Shapely polygons in the xy plane, pushed back by depth, then moved by matrix per keyframe."""
        rings = [np.array(r.coords)[:-1] for p in polys for r in (p.exterior, *p.interiors)]
        ccw = []
        for p in polys:
            ccw += [p.exterior.is_ccw] + [not r.is_ccw for r in p.interiors]
        rings = [r if ok else r[::-1] for r, ok in zip(rings, ccw)]
        walls = {}
        for r in rings:
            for a, b in zip(r, np.roll(r, -1, 0)):
                d = b - a
                key = round(math.degrees(math.atan2(d[1], d[0]))) % 360
                quad = np.array([[*a, 0], [*a, -depth], [*b, -depth], [*b, 0]])
                walls.setdefault(key, []).append(quad)
        o, u, v = np.moveaxis(self.place([[0, 0, 0], [1, 0, 0], [0, 1, 0]], matrix), 1, 0)
        front_seen = np.einsum("ni,ni->n", np.cross(u - o, v - o), self.eye - o) > 0
        for quads in walls.values():
            placed = [self.place(q, matrix) for q in quads]
            self._wall(placed, side, extra, show, lit, front_seen)
        for z, colour, flip in ((-depth, back or side, True), (0, front, False)):
            placed = [self.place(np.c_[r, np.full(len(r), z)], matrix) for r in rings]
            tri = self.place([[0, 0, z], [0, 1, z], [1, 0, z]] if flip else [[0, 0, z], [1, 0, z], [0, 1, z]], matrix)
            self.face(placed, tri, colour, extra + ' fill-rule="evenodd"' * (len(rings) > 1), lit, show)

    def _wall(self, quads, colour, extra, show, lit, front):
        """Parallel walls share a colour, so they share a path; each is culled on its own."""
        q0 = quads[0]
        normal = np.cross(q0[:, 1] - q0[:, 0], q0[:, 3] - q0[:, 0])
        size = np.linalg.norm(normal, axis=1, keepdims=True)
        normal = normal / np.where(size == 0, 1, size)
        loops, seen = [], False
        for q in quads:
            hidden = np.einsum("ni,ni->n", normal, self.eye - q[:, 0]) <= 1e-9
            v = self.view(q)
            f = self.flat(v)
            # a wall turned away folds into its edge on whichever cap is in view
            f[hidden & front] = f[hidden & front][:, [0, 0, 3, 3]]
            f[hidden & ~front] = f[hidden & ~front][:, [1, 1, 2, 2]]
            gone = v[..., 2].max(1) < NEAR
            f[gone] = f[gone][:, :1]
            hidden |= gone
            seen |= not hidden.all()
            loops.append(f)
        if seen:
            self.path(loops, self.shade(colour, normal) if lit else colour, extra, show)

    def box(self, w, h, d, matrix, front, side=None, top=None, **kw):
        """A box centred on x and z that stands on y=0."""
        x, z = w / 2, d / 2
        c = {"front": ([-x, 0, z], [x, 0, z], [x, h, z], [-x, h, z]), "back": ([x, 0, -z], [-x, 0, -z], [-x, h, -z], [x, h, -z]),
             "right": ([x, 0, z], [x, 0, -z], [x, h, -z], [x, h, z]), "left": ([-x, 0, -z], [-x, 0, z], [-x, h, z], [-x, h, -z]),
             "top": ([-x, h, z], [x, h, z], [x, h, -z], [-x, h, -z])}
        paint = {"front": front, "back": front, "right": side or front, "left": side or front, "top": top or front}
        for name, pts in c.items():
            p = self.place(pts, matrix)
            self.face([p], p, paint[name], **kw)

    def sheet(self, pts, matrix, colour, extra="", lit=False, show=None, one_sided=False):
        """A flat polygon, seen from both sides unless told otherwise."""
        p = self.place(pts, matrix)
        self.face([p], p, colour, extra, lit, show, two_sided=not one_sided)

    def line(self, pts, matrix, colour, width, extra="", show=None):
        """An open polyline in 3D; width is in drawing pixels."""
        f = self.flat(self.view(self.place(pts, matrix) if np.ndim(pts) == 2 else pts))
        self.path([f], colour, f' class="l" style="stroke-width:{width * UNIT}"{extra}', show, closed=False)

    def word(self, text, height, depth, matrix, front, side, letter=None, show=None, **kw):
        """Extruded lettering standing on y=0, centred on x. letter(i, count) may move each letter.

        Letters are painted far to near. Which end is far depends on the side the camera is on, so
        each letter is written once per side and only the right copy is visible.
        """
        letters, width = layout(text, height)
        matrix = np.broadcast_to(matrix, (self.n, 4, 4))
        eye = np.einsum("nij,nj->ni", np.linalg.inv(matrix), np.c_[self.eye, np.ones(self.n)])[:, 0]
        for order in (1, -1):
            for i in range(len(letters))[::order]:
                x, w, polys = letters[i]
                mid = x + w / 2 - width / 2
                near = (eye - mid) * order > (0 if order > 0 else -1e-9)
                m = matrix @ move(mid) @ (letter(i, len(letters)) if letter else np.eye(4)) @ move(-w / 2)
                colours = [c[i % len(c)] if isinstance(c, (list, tuple)) else c for c in (front, side)]
                self.prism(polys, depth, m, *colours, show=near if show is None else near & show, **kw)
        return width

    def decal(self, text, height, matrix, colour, lit=False, show=None, anchor=0.5, two_sided=False):
        """Lettering painted on a surface: centred in the plane z=0 of matrix."""
        letters, width = layout(text, height)
        loops = [self.place([(x + px - width * anchor, py - height / 2, 0) for px, py in list(r.coords)[:-1]], matrix)
                 for x, _, polys in letters for p in polys for r in (p.exterior, *p.interiors)]
        self.face(loops, self.place([[0, 0, 0], [1, 0, 0], [0, 1, 0]], matrix), colour, ' fill-rule="evenodd"', lit, show, two_sided)
        return width


def orbit(t, centre, reach, phase=0.0, turns=(1, 2)):
    """A point that wanders in a closed figure of eight."""
    a = 2 * np.pi * (t + phase)
    return np.c_[centre[0] + reach[0] * np.sin(turns[0] * a), centre[1] + reach[1] * np.sin(turns[1] * a)]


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
