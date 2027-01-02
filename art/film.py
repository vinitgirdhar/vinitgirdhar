"""Real 3D scenes, filmed: solids, lamps and a camera go in, a looping picture (animated AVIF) comes out.

A README may only show pictures. Drawing the scenes live as animated SVG made the browser repaint thousands of shapes
for every refresh of the screen, and it dropped whole areas of the page when it fell behind. A film costs it nothing.
Chrome does the drawing (film.js) and ffmpeg the packing, so both have to be installed.
"""
import json
import os
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import shapely
from playwright.sync_api import sync_playwright
from shapely.geometry import Polygon, box as rect

from block import layout
from engine import THEMES, mix

HERE = Path(__file__).parent


def linear(colour):
    c = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# ---- solids: each is an array of corners, three per triangle: x, y, z and the way the surface faces ------------

def _ring(points, outward_left=False):
    """Per edge: its two corners and the directions the wall faces there, rounded off where the corner is blunt."""
    p = np.asarray(points, float)
    q = np.roll(p, -1, 0)
    d = (q - p) / np.linalg.norm(q - p, axis=1, keepdims=True)
    n = np.c_[d[:, 1], -d[:, 0]]
    blunt = (n * np.roll(n, 1, 0)).sum(1) > 0.8  # between this edge and the one before
    both = n + np.roll(n, 1, 0)
    both = both / np.maximum(np.linalg.norm(both, axis=1, keepdims=True), 1e-9)
    first = np.where(blunt[:, None], both, n)
    last = np.where(np.roll(blunt, -1)[:, None], np.roll(both, -1, 0), n)
    inner = -(n + np.roll(n, 1, 0)) / (1 + (n * np.roll(n, 1, 0)).sum(1, keepdims=True)).clip(0.3)
    return p, q, first, last, inner


def _quads(a, b, c, d, na, nb, nc, nd):
    return np.concatenate([np.stack([np.c_[v, n] for v, n in tri], 1).reshape(-1, 6) for tri in (((a, na), (b, nb), (c, nc)), ((a, na), (c, nc), (d, nd)))])


def slab(polys, depth, bevel=0.0):
    """Flat shapes given thickness: the front at z=0 with its edge planed off, the back at z=-depth."""
    out = []
    for poly in polys if isinstance(polys, (list, tuple)) else [polys]:
        poly = shapely.geometry.polygon.orient(poly)
        rings, lids = [np.array(r.coords)[:-1] for r in (poly.exterior, *poly.interiors)], []
        for ring in rings:
            p, q, n0, n1, inner = _ring(ring)
            at = lambda v, z: np.c_[v, np.full(len(v), z)]
            flat = lambda n: np.c_[n, np.zeros(len(n))]
            out.append(_quads(at(p, -depth), at(q, -depth), at(q, -bevel), at(p, -bevel), flat(n0), flat(n1), flat(n1), flat(n0)))
            lid = p + inner * bevel
            lids.append(lid)
            if bevel:
                lean = lambda n: np.c_[n, np.ones(len(n))] / 2 ** 0.5
                out.append(_quads(at(p, -bevel), at(q, -bevel), at(np.roll(lid, -1, 0), 0), at(lid, 0), lean(n0), lean(n1), lean(n1), lean(n0)))
        for shape, z, way in ((Polygon(lids[0], lids[1:]), 0, 1), (poly, -depth, -1)):
            for tri in shapely.constrained_delaunay_triangles(shape if shape.is_valid else shape.buffer(0)).geoms:
                c = np.array(tri.exterior.coords)[:3]
                out.append(np.c_[c, np.full(3, z), np.tile([0, 0, way], (3, 1))])
    return np.concatenate(out)


def block(w, h, d, bevel=0.0):
    """A box standing on y=0, centred on x and z."""
    return slab(rect(-w / 2, 0, w / 2, h), d, bevel) + [0, 0, d / 2, 0, 0, 0]


def rounded(w, h, r, steps=6):
    """A flat rounded rectangle about the origin."""
    return rect(-w / 2 + r, -h / 2 + r, w / 2 - r, h / 2 - r).buffer(r, quad_segs=steps)


def rod(length, r, sides=12):
    """A round bar up the y axis from 0."""
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    mesh = slab(Polygon(np.c_[r * np.cos(a), r * np.sin(a)]), length)
    return mesh[:, [0, 2, 1, 3, 5, 4]] * [1, -1, 1, 1, -1, 1]


def words(text, height, depth, bevel=0.0, anchor=0.5):
    """Raised lettering standing on y=0."""
    letters, width = layout(text, height)
    mesh = np.concatenate([slab([shapely.affinity.translate(p, x) for p in polys], depth, bevel) for x, _, polys in letters])
    return mesh - [width * anchor, 0, 0, 0, 0, 0]


def sweep(path, across, profile):
    """A profile (points: sideways, up) carried along a path with the given sideways directions."""
    path, across = np.asarray(path, float), np.asarray(across, float)
    ahead = np.gradient(path, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    across = across - ahead * (across * ahead).sum(1, keepdims=True)
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    up = np.cross(across, ahead)
    p, q, n0, n1, _ = _ring(profile)
    lift = lambda v, k: across[k] * v[0] + up[k] * v[1]
    out, a, b = [], slice(0, -1), slice(1, None)
    for i in range(len(p)):
        at = [path[k] + lift(v[i], k) for k, v in ((a, p), (a, q), (b, q), (b, p))]
        out.append(_quads(*at, *(lift(n[i], k) for k, n in ((a, n0), (a, n1), (b, n1), (b, n0)))))
    return np.concatenate(out)


def between(a, b):
    """The matrix that carries the unit y axis from a to b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    y = b - a
    side = np.cross(y, [0, 0, 1] if abs(y[2]) < 0.9 * np.linalg.norm(y) else [1, 0, 0])
    side /= np.linalg.norm(side)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = side, y, np.cross(side, y / np.linalg.norm(y)), a
    return m


# ---- the scene --------------------------------------------------------------------------------------------------

class Film:
    def __init__(self, theme, width, height, seconds, still_at=0.0, fps=60):
        self.night = theme == "dark"
        self.page, self.ink, self.accent = THEMES[theme]
        self.w, self.h, self.seconds, self.fps = width, height, seconds, fps
        self.frames = round(seconds * fps)
        self.n, self.still = self.frames + 1, round(still_at * self.frames) % self.frames
        self.t = np.arange(self.n) / self.frames
        self.groups, self.data, self.size = {}, [], 0
        self.look = dict(haze=self.page, thick=0.0, wet=False, rough=0.02, bounce=0.22, bloom=0.0, keep=1.0, cut=0.0, near=0.1, shutter=0.5)
        self.light((0.45, 0.8, 0.6), 0.75, 0.75)

    def tone(self, k):
        """0 is the page, 1 is full ink."""
        return mix(self.page, self.ink, k)

    def light(self, sun, sunny, sky, spread=0.09):
        """One lamp with a soft edge, and an even glow from everywhere above."""
        self.lamps = (np.asarray(sun, float) / np.linalg.norm(sun), sunny, sky, spread)

    def camera(self, eye, target, fov, middle=None, reach=10.0, centre=None, roll=0.0):
        """middle and reach: the ball that shadows are worked out for."""
        row = lambda v: np.broadcast_to(np.asarray(v, float), (self.n, 3))
        eye, target = row(eye), row(target)
        ahead = target - eye
        ahead = ahead / np.linalg.norm(ahead, axis=1, keepdims=True)
        up = np.broadcast_to([0.0, 1.0, 0.0], (self.n, 3)).copy()
        right = np.cross(ahead, up)
        right /= np.linalg.norm(right, axis=1, keepdims=True)
        a = np.radians(np.broadcast_to(roll, (self.n,)))[:, None]
        up = np.cross(right, ahead) * np.cos(a) + right * np.sin(a)
        focal = self.w / 2 / np.tan(np.radians(np.broadcast_to(np.asarray(fov, float), (self.n,))) / 2)
        cx, cy = centre or (self.w / 2, self.h / 2)
        one = np.ones(self.n)
        self.shot = np.c_[eye, 0 * eye, up, ahead, focal, one * cx, one * cy, row(target if middle is None else middle), one * reach, one]

    def add(self, mesh, pose=None, colour=None, emit=0.0, gloss=0.0, cast=True, haze=True, lit_windows=False, show=None):
        """pose: one 4x4 matrix, or one per frame. gloss below 0 is wet ground. show: a yes or no per frame."""
        pose = np.eye(4) if pose is None else np.asarray(pose, float)
        pose = pose[0] if pose.ndim == 3 and len(pose) == 1 else pose
        group = self.groups.setdefault(id(mesh), dict(mesh=mesh, parts=[]))
        part = dict(pose=self._store(pose[..., :3, :].reshape(-1)), paint=[*linear(colour or self.ink), emit], stuff=[gloss, float(cast), float(haze), float(lit_windows)])
        if show is not None:
            part["show"] = self._store(np.asarray(show, float))
        group["parts"].append(part)

    def _store(self, values):
        values = np.asarray(values, np.float32).ravel()
        self.data.append(values)
        self.size += len(values)
        return [self.size - len(values), len(values)]

    def _lamps(self, passes):
        sun, sunny, sky, spread = self.lamps
        side = np.cross(sun, [0, 0, 1.0])
        side /= np.linalg.norm(side)
        other, out = np.cross(side, sun), []
        from_sun = passes // 3
        for i in range(passes):
            if i % 3 == 0 and i // 3 < from_sun:
                k = i // 3
                r, a = spread * ((k + 0.5) / from_sun) ** 0.5, k * 2.39996
                d, power = sun + side * r * np.cos(a) + other * r * np.sin(a), sunny * passes / from_sun
            else:
                k = i - min(i // 3 + 1, from_sun)
                y, a = (k + 0.5) / (passes - from_sun), k * 2.39996
                d, power = np.array([np.cos(a) * (1 - y * y) ** 0.5, y, np.sin(a) * (1 - y * y) ** 0.5]), 2 * sky * passes / (passes - from_sun)
            out.append([*(d / np.linalg.norm(d)), power, power, power])
        return np.array(out)

    def packed(self, shots, passes):
        keep, self.data, size, self.size = list(self.data), list(self.data), self.size, self.size
        groups = [dict(shape=self._store(g["mesh"]), parts=g["parts"]) for g in self.groups.values()]
        head = {**self.look, "haze": linear(self.look["haze"]).tolist(), "page": [int(self.page[i:i + 2], 16) / 255 for i in (1, 3, 5)], "width": self.w, "height": self.h, "passes": passes,
                "shots": [int(k) for k in shots], "groups": groups, "camera": self._store(self.shot), "lamps": self._store(self._lamps(passes))}
        text = json.dumps(head).encode()
        blob = len(text).to_bytes(4, "little") + text + b"\0" * (-len(text) % 4) + np.concatenate(self.data).tobytes()
        self.data, self.size = keep, size
        return blob

    def shoot(self, shots, take, passes=48):
        """Draw these frames and hand each one to take(bytes), as a PNG."""
        blob, page = self.packed(shots, passes), b"<!doctype html><canvas></canvas><script src=film.js></script>"
        files = {"/": (page, "text/html"), "/film.js": ((HERE / "film.js").read_bytes(), "text/javascript"), "/scene": (blob, "application/octet-stream")}
        turn_up, taken, broken = threading.Condition(), [0], []

        class Desk(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                body, kind = files.get(self.path, (b"", "text/plain"))
                self.answer(body, kind)

            def do_POST(self):  # several arrive at once; they are taken in the order they were shot
                frame = self.rfile.read(int(self.headers["Content-Length"]))
                with turn_up:
                    turn_up.wait_for(lambda: taken[0] == int(self.path.rsplit("/", 1)[1]) or broken)
                    try:
                        if not broken:
                            take(frame)
                    except Exception as error:  # ffmpeg gave up
                        broken.append(error)
                    taken[0] += 1
                    turn_up.notify_all()
                self.answer(b"", "text/plain", 500 if broken else 200)

            def answer(self, body, kind, status=200):
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        desk = ThreadingHTTPServer(("127.0.0.1", 0), Desk)  # Chrome may open a second line while the first is still busy
        threading.Thread(target=desk.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as pw:
                chrome = pw.chromium.launch(channel="chrome", args=["--force_high_performance_gpu"])
                tab = chrome.new_page()
                tab.set_default_timeout(0)
                tab.goto(f"http://127.0.0.1:{desk.server_port}/")
                chip = tab.evaluate("film()")
                chrome.close()
        except Exception as error:
            raise (broken[0] if broken else error) from error
        finally:
            desk.shutdown()
            desk.server_close()
        return chip


PIPE = ["ffmpeg", "-v", "error", "-y", "-f", "image2pipe", "-c:v", "png"]
COLOUR = ["-color_range", "pc", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "iec61966-2-1"]
TO_YUV = "scale=out_color_matrix=bt709:out_range=pc:flags=accurate_rnd+full_chroma_int,format=yuv420p10le"


def save(film, path, crf, passes):
    """The looping film, and a half-size one for phones. One that fails halfway must not replace a good one."""
    drafts = {path.with_name("draft-" + p.name): p for p in (path, path.with_stem(path.stem + "-phone"))}
    command = [*PIPE, "-framerate", str(film.fps), "-i", "-"]
    for draft, shrink, quality in zip(drafts, ("", "scale=iw/2:-2:flags=area,"), (crf, crf - 4)):
        command += ["-vf", shrink + TO_YUV, *COLOUR, "-c:v", "libsvtav1", "-preset", "5", "-crf", str(quality), "-svtav1-params", "tune=0:lp=4", "-loop", "0", str(draft)]
    pack = subprocess.Popen(command, stdin=subprocess.PIPE, env={**os.environ, "SVT_LOG": "1"})
    try:
        film.shoot(range(film.frames), pack.stdin.write, passes)
        pack.stdin.close()
        if pack.wait():
            raise RuntimeError(f"ffmpeg could not pack {path}")
    except BaseException:
        pack.kill()
        pack.wait()
        for draft in drafts:
            draft.unlink(missing_ok=True)
        raise
    for draft, final in drafts.items():
        draft.replace(final)


def save_still(film, path, passes=96):
    """One frame of it, for readers who asked their system for less motion and for browsers that cannot play the film."""
    film.shoot([film.still], lambda frame: subprocess.run([*PIPE, "-i", "-", "-c:v", "libwebp", "-preset", "drawing", "-quality", "92", str(path)], input=frame, check=True), passes)
