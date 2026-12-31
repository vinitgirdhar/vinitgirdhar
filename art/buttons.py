"""Buttons in the same lettering, with the same cut corners. Sizes are in layout pixels."""
from block import flat_path, layout
from engine import CARD, NIGHT, PANEL, THEMES, UNIT, mix, polygon

# Every button fills its share of a project card, so the whole page keeps the same edges: a left half, a right
# half, or one long button. Solid is the one to press first.
BARS = {"portfolio-left": ("PORTFOLIO", True), "linkedin-right": ("LINKEDIN", False), "instagram-left": ("INSTAGRAM", False), "email-right": ("EMAIL", False),
        "code-left": ("CODE", False), "code-full": ("CODE", False), "live-right": ("LIVE", True), "website-right": ("WEBSITE", True),
        "website-apk-right": ("WEBSITE + APK", True), "open-app-right": ("OPEN APP", True)}
GREY = "#7d8590"  # reads on white and on black


def plate(text, box, size, cap, cut, face, edge, ink, arrow=True):
    """An eight-sided plate with its label in the middle, and an arrow out of the corner."""
    (x, y, w, h), (wide, tall) = box, size
    label = layout(text, cap)[1]
    cap *= min(1, (w - 12) / label)
    whole = layout(text, cap)[1] + (cap + 8 if arrow else 0)
    a, b, c, d = x + 1, y + 1, x + w - 1, y + h - 1
    shape = polygon([(a + cut, b), (c - cut, b), (c, b + cut), (c, d - cut), (c - cut, d), (a + cut, d), (a, d - cut), (a, b + cut)])
    left, base = x + (w - whole) / 2, y + (h + cap) / 2
    out = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {wide * UNIT} {tall * UNIT}" width="{wide}" height="{tall}" role="img"><title>{text}</title>'
           f'<path d="{shape}" fill="{face}" stroke="{edge}" stroke-width="{1.5 * UNIT}"/>'
           f'<path d="{flat_path(text, left * UNIT, base * UNIT, cap * UNIT)}" fill="{ink}" fill-rule="evenodd"/>')
    if arrow:
        px, py, r = (left + whole - cap + 1) * UNIT, (base - 1) * UNIT, (cap - 2) * UNIT
        out += f'<path d="M{px:.0f} {py:.0f}l{r:.0f} {-r:.0f}m{-r * 0.72:.0f} 0h{r * 0.72:.0f}v{r * 0.72:.0f}" fill="none" stroke="{ink}" stroke-width="{2 * UNIT}"/>'
    return out + "</svg>"


def bar(text, side, card, tall, cap, cut, paint, arrow):
    """A button as wide as its share of the card, lined up with the window above it. card: the card's width on screen."""
    outer, inner = (PANEL[0] - CARD[0]) / CARD[1] * card, card / 85
    wide = card if side == "full" else card / 2
    left = inner if side == "right" else outer
    right = inner if side == "left" else outer
    return plate(text, (left, 0, wide - left - right, tall), (wide, tall), cap, cut, *paint, arrow)


def draw_all(folder):
    folder.mkdir(parents=True, exist_ok=True)
    save = lambda name, svg: (folder / f"{name}.svg").write_text(svg, encoding="utf-8", newline="\n")
    for theme, (page, ink, _) in THEMES.items():
        paint = {True: (ink, ink, page), False: (page, mix(page, ink, 0.4), ink)}
        for name, (text, solid) in BARS.items():
            save(f"{name}-{theme}", bar(text, name.rsplit("-", 1)[1], 423, 42, 11, 8, paint[solid], True))
    # a phone shows them at a third of the size, so it gets its own; one drawing serves both themes there
    for name, (text, solid) in BARS.items():
        colours = (THEMES["dark"][2], THEMES["dark"][2], NIGHT) if solid else ("none", GREY, GREY)
        save(f"{name}-phone", bar(text, name.rsplit("-", 1)[1], 154, 34, 8, 5, colours, False))
