import json, sys
from pathlib import Path
SKILL_DIR = Path(r"C:\Users\darai\.claude\skills\ppt-master")
sys.path.insert(0, str(SKILL_DIR / "scripts"))
from svg_slide import Grid, Rect, Slide
project = Path(__file__).resolve().parents[1]
FIG = json.loads((Path(__file__).parent / "figdata.json").read_text())   # real Kepler data, KIC 9651234
FONT = "Segoe UI"
NAVY, INK, MUTED, GRID, PALE = "#0A1326", "#17202E", "#55627A", "#D5DDE8", "#F1F5FA"
BLUE, SKY, GREY, GOLD, WHITE, MIST = "#1B64BE", "#8FB8EA", "#8A97AB", "#F7B52C", "#FFFFFF", "#B4C2D8"
RUST = "#C2410C"
TITLE, SUB, BODY, NOTE = 38, 26, 21, 16
CHART = dict(bg=WHITE, surface=WHITE, text=INK, secondary_text=MUTED, grid=GRID, border=GRID, font_family=FONT, accent=BLUE)
L, R, W = 72, 1208, 1136

def page(role="content", bg=WHITE):
    return Slide(project_path=project, role=role, lang="en-GB", bg=bg, font=FONT)

def footer(s, n):
    with s.group("footer", role="footer") as g:
        g.text(L, 676, 500, "Exoplanet Finder", size=14, color=MUTED)
        g.text(R, 676, 100, str(n), size=14, color=MUTED, align="right")

def star(s, g, cx, cy, r, planet=None):
    grad = s.radial_gradient([(0, "#FFF0D9"), (0.62, "#FFEBCB"), (1, "#C98A52")])
    g.circle(cx, cy, r, fill=grad)
    if planet:
        g.circle(*planet, fill=NAVY)

def trace(g, xs, ys, x0, y0, w, h, lo, hi, **k):
    """Draw a data series as one line inside a box."""
    a, b = min(xs), max(xs)
    pts = [(x0 + (x - a) / (b - a) * w, y0 + (hi - y) / (hi - lo) * h) for x, y in zip(xs, ys)]
    g.path("M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts), fill="none", join="round", **k)
    return pts
