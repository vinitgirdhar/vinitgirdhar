"""Draws every picture in the README, once per theme: python art/build.py [scene ...]  (needs numpy and shapely)"""
import gzip
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import buttons
import intro
import projects
from engine import THEMES

OUT = Path(__file__).parent.parent / "assets"
SCENES = {f.__name__: f for f in (
    intro.hero, intro.year, intro.results, intro.skills, projects.gatisaarth, projects.hevy, projects.token_optimizer, projects.airdrop,
    projects.nagarflow, projects.grid, projects.crackmap, projects.nirogya, projects.mafia, projects.imposter, projects.brain_glitch)}
SCENES |= {f"title-{key}": intro.title(text) for key, text in {
    "achievements": "ACHIEVEMENTS", "android": "ANDROID APPS", "personal": "PERSONAL PROJECTS", "open-source": "OPEN SOURCE + DEV TOOLS",
    "games": "GAMES", "stack": "STACK"}.items()}


def draw(name):
    start, report = time.time(), f"{name:20}"
    for theme in THEMES:
        scene = SCENES[name](theme)
        data = scene.svg().encode()
        (OUT / f"{name}-{theme}.svg").write_bytes(data)
    return report + f"{len(data) / 1024:7.0f} KB {len(gzip.compress(data)) / 1024:6.0f} KB sent {len(scene.body):5} shapes {time.time() - start:5.1f}s"


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    buttons.draw_all(OUT / "ui")
    with ProcessPoolExecutor(4) as pool:
        for line in pool.map(draw, sys.argv[1:] or list(SCENES)):
            print(line)
