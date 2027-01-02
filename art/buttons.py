"""Buttons in the same lettering, with the same cut corners. Sizes are in layout pixels."""
from block import flat_path, layout
from engine import NIGHT, THEMES, UNIT, mix, polygon

# Two rows of buttons, each as wide as the page: name, label, and whether it is the one to press first
ROWS = ((("portfolio", "PORTFOLIO", True), ("linkedin", "LINKEDIN", False), ("instagram", "INSTAGRAM", False), ("email", "EMAIL", False)),
        (("play-mafia", "PLAY MAFIA", False), ("play-imposter", "PLAY IMPOSTER", False), ("play-brain-glitch", "PLAY BRAIN GLITCH", False)))
GREY = "#7d8590"  # reads on white and on black


def plate(text, box, size, cap, cut, face, edge, ink, arrow=True):
    """An eight-sided plate with its label in the middle, and an arrow out of the corner."""
    (x, y, w, h), (wide, tall) = box, size
    cap *= min(1, (w - 12) / layout(text, cap)[1])
    whole = layout(text, cap)[1] + (cap + 8 if arrow else 0)
    a, b, c, d = x + 1, y + 1, x + w - 1, y + h - 1
    shape = polygon([(a + cut, b), (c - cut, b), (c, b + cut), (c, d - cut), (c - cut, d), (a + cut, d), (a, d - cut), (a, b + cut)])
    left, base = x + (w - whole) / 2, y + (h + cap) / 2
    out = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {wide * UNIT:g} {tall * UNIT:g}" width="{wide:g}" height="{tall:g}" role="img"><title>{text}</title>'
           f'<path d="{shape}" fill="{face}" stroke="{edge}" stroke-width="{1.5 * UNIT}"/>'
           f'<path d="{flat_path(text, left * UNIT, base * UNIT, cap * UNIT)}" fill="{ink}" fill-rule="evenodd"/>')
    if arrow:
        px, py, r = (left + whole - cap + 1) * UNIT, (base - 1) * UNIT, (cap - 2) * UNIT
        out += f'<path d="M{px:.0f} {py:.0f}l{r:.0f} {-r:.0f}m{-r * 0.72:.0f} 0h{r * 0.72:.0f}v{r * 0.72:.0f}" fill="none" stroke="{ink}" stroke-width="{2 * UNIT}"/>'
    return out + "</svg>"


def row(buttons, page, gap, *rest):
    """(name, drawing) for a row of buttons: equal plates, equal gaps, and no gap at the two ends."""
    share, count = page / len(buttons), len(buttons)
    wide = (page - gap * (count - 1)) / count
    for i, (name, text, solid) in enumerate(buttons):
        yield name, plate(text, (i * (wide + gap) - i * share, 0, wide, rest[0]), (share, rest[0]), *rest[1:3], *rest[3][solid], rest[4])


def draw_all(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for theme, (page, ink, _) in THEMES.items():
        paint = {True: (ink, ink, page), False: (page, mix(page, ink, 0.4), ink)}
        save(folder, theme, [b for r in ROWS for b in row(r, 846, 846 * 24 / 1200 if len(r) == 3 else 14, 42, 11, 8, paint, True)])
    # a phone shows them at a third of the size, so it gets its own; one drawing serves both themes there
    accent = THEMES["dark"][2]
    paint = {True: (accent, accent, NIGHT), False: ("none", GREY, GREY)}
    save(folder, "phone", [b for r in ROWS for b in row(r, 356, 7, 34, 8, 5, paint, False)])


def save(folder, theme, drawings):
    for name, svg in drawings:
        (folder / f"{name}-{theme}.svg").write_text(svg, encoding="utf-8", newline="\n")
