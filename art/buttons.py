"""Buttons and tags in the same lettering, with the same cut corners. Sizes are in layout pixels."""
from block import flat_path, layout
from engine import THEMES, UNIT, mix, polygon

LINKS = {"code": ("CODE", True), "live": ("LIVE", False), "website": ("WEBSITE", False), "website-apk": ("WEBSITE + APK", False),
         "open-app": ("OPEN APP", False), "portfolio": ("PORTFOLIO", True), "linkedin": ("LINKEDIN", False),
         "instagram": ("INSTAGRAM", False), "email": ("EMAIL", False)}
TAGS = ("Flutter", "Kalman filter", "TensorFlow Lite", "TypeScript", "PWA", "Python", "Flask", "Next.js", "Gemini", "n8n", "Machine learning",
        "Time series", "MediaPipe", "PyTorch", "YOLOv8", "FastAPI", "React", "JavaScript", "Manifest V3")
BUTTON, TAG = 40, 26  # heights


def slug(text):
    return "tag-" + text.lower().replace(" ", "-").replace(".", "")


def plate(text, theme, height, cap, pad, cut, face, edge, ink, arrow):
    """An eight-sided plate with a label and, for links, an arrow out of the corner."""
    label = layout(text, cap)[1]
    w = round(label + 2 * pad + (cap + 9 if arrow else 0))
    i, h = 1, height - 1
    shape = polygon([(i + cut, i), (w - i - cut, i), (w - i, i + cut), (w - i, h - cut), (w - i - cut, h), (i + cut, h), (i, h - cut), (i, i + cut)])
    base = (height + cap) / 2
    out = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w * UNIT} {height * UNIT}" width="{w}" height="{height}" role="img"><title>{text}</title>'
           f'<path d="{shape}" fill="{face}" stroke="{edge}" stroke-width="{1.5 * UNIT if arrow else UNIT}"/>'
           f'<path d="{flat_path(text, pad * UNIT, base * UNIT, cap * UNIT)}" fill="{ink}" fill-rule="evenodd"/>')
    if arrow:
        x, y, a = (w - pad - cap + 1) * UNIT, (base - 1) * UNIT, (cap - 2) * UNIT
        out += f'<path d="M{x:.0f} {y:.0f}l{a:.0f} {-a:.0f}m{-a * 0.72:.0f} 0h{a * 0.72:.0f}v{a * 0.72:.0f}" fill="none" stroke="{ink}" stroke-width="{2 * UNIT}"/>'
    return out + "</svg>"


def draw_all(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for theme, (page, ink, _) in THEMES.items():
        for name, (text, solid) in LINKS.items():
            svg = plate(text, theme, BUTTON, 13, 18, 8, ink if solid else page, ink if solid else mix(page, ink, 0.45), page if solid else ink, True)
            (folder / f"{name}-{theme}.svg").write_text(svg, encoding="utf-8", newline="\n")
        for text in TAGS:
            svg = plate(text.upper(), theme, TAG, 9, 10, 5, mix(page, ink, 0.05), mix(page, ink, 0.22), mix(page, ink, 0.72), False)
            (folder / f"{slug(text)}-{theme}.svg").write_text(svg, encoding="utf-8", newline="\n")
