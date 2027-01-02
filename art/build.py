"""Makes every picture in the README, once per theme: python art/build.py [scene ...]

Needs numpy, shapely and playwright from pip, plus Chrome and ffmpeg. All of it takes about ten minutes.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import buttons
import games
import me
import mumbai
from engine import THEMES
from film import save, save_still

OUT = Path(__file__).parent.parent / "assets"
SCENES = {f.__name__: f for f in (mumbai.arrival, mumbai.board, mumbai.route, me.skills, me.year, games.mafia, games.imposter, games.brain_glitch)}
ONE_THEME = {"board"}  # a departures board is black, whatever the page is


def make(job):
    name, theme = job
    start, film = time.time(), SCENES[name](theme)
    path = OUT / f"{name}-{theme}.avif"
    small = film.w < 1000
    save(film, path, crf=46 if small else 50, passes=64 if small else 32)
    save_still(film, path.with_name(path.stem + "-still.webp"))
    return f"{name:13} {theme:6} {film.frames} frames {path.stat().st_size / 1024:6.0f} KB {time.time() - start:5.0f}s"


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    buttons.draw_all(OUT / "ui")
    jobs = [(name, theme) for name in sys.argv[1:] or SCENES for theme in (["dark"] if name in ONE_THEME else THEMES)]
    with ProcessPoolExecutor(3) as pool:
        for line in pool.map(make, jobs):
            print(line, flush=True)
