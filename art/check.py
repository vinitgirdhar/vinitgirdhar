"""Looks through every film for what a reader would call a bug: a blank moment, a flash, or a jump where it starts over.

python art/check.py   (needs numpy and ffmpeg)
"""
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).parent.parent / "assets"


def faults(path):
    # the file holds a still picture first and the film second
    small = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:1", "-vf", "scale=96:40:flags=area,format=gray", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    f = np.frombuffer(small, np.uint8).reshape(-1, 40, 96).astype(float)
    page = np.median(np.r_[f[:, 0, 0], f[:, 0, -1]])
    drawn = (np.abs(f - page) > 10).mean((1, 2))  # how much of each frame is more than bare page
    step = np.abs(f - np.roll(f, 1, 0)).mean((1, 2))  # step[0] is the jump from the last frame back to the first
    flash = np.minimum(step, np.roll(step, -1)) - np.abs(np.roll(f, 1, 0) - np.roll(f, -1, 0)).mean((1, 2))  # unlike both neighbours, which agree
    near = np.sort(np.r_[step[-15:], step[1:16]])[-4:].mean()
    out = []
    if drawn.min() < 0.1:
        out.append(f"almost blank at frame {drawn.argmin()}")
    if flash.max() > 2:
        out.append(f"flash at frame {flash.argmax()}")
    if step[0] > 3 * near + 0.5:
        out.append("jumps when it starts over")
    return f"{path.name:22} {len(f):5} frames  least drawn {drawn.min():4.0%}  biggest flash {max(flash.max(), 0):4.1f}  restart {step[0]:4.1f} (around it {near:4.1f})  " + (", ".join(out) or "ok"), bool(out)


if __name__ == "__main__":
    films = [p for p in sorted(ASSETS.glob("*.avif")) if p.stem.endswith(("dark", "light"))]  # the phone ones are the same frames
    with ProcessPoolExecutor(6) as pool:
        results = list(pool.map(faults, films))
    print("\n".join(line for line, _ in results))
    sys.exit(any(bad for _, bad in results) or not films)
