from deck_common import *
def build():
    s = page()
    with s.group("title") as g:
        g.text(L, 52, W, "Each light curve becomes two short sequences", size=TITLE, color=INK, weight="bold")
    w, gap = 252, 42.7
    xs = [L + i * (w + gap) for i in range(4)]
    raw, flat, med = FIG["raw"], FIG["flat"], FIG["med"]
    heads = [("raw", "1. Download", "About a year of Kepler readings for one star"),
             ("flat", "2. Clean", "Remove outliers and the star's own slow changes"),
             ("fold", "3. Fold", "Lay every orbit on top of the last, so the dips line up"),
             ("views", "4. Summarise", "201 values for the whole orbit, 61 for the close-up")]
    for x, (key, h, t) in zip(xs, heads):
        with s.group("step-" + key) as g:
            g.rect(x, 150, w, 270, fill=PALE)
            if key == "raw":
                trace(g, [a for a, _ in raw], [b for _, b in raw], x + 14, 176, w - 28, 218, .9988, 1.0009, stroke=MUTED, stroke_width=2)
            elif key == "flat":
                trace(g, [a for a, _ in flat], [b for _, b in flat], x + 14, 176, w - 28, 218, .9988, 1.0009, stroke=MUTED, stroke_width=2)
            elif key == "fold":
                trace(g, [a for a, _ in med], [b for _, b in med], x + 14, 176, w - 28, 218, -1200, 900, stroke=BLUE, stroke_width=3)
            else:
                trace(g, list(range(201)), FIG["g"], x + 14, 162, w - 28, 112, -1.05, .6, stroke=BLUE, stroke_width=2)
                trace(g, list(range(61)), FIG["l"], x + 14, 296, w - 28, 112, -1.05, .6, stroke=BLUE, stroke_width=3)
            y = g.text(x, 438, w, h, size=24, color=INK, weight="bold")
            g.text(x, y + 4, w, t, size=20, color=MUTED)
    for i in range(3):
        with s.group(f"arrow-{i + 1}") as g:
            g.line(xs[i] + w + 8, 285, xs[i + 1] - 8, 285, stroke=INK, stroke_width=2, marker_end="arrow")
    footer(s, 5)
    with s.group("source", role="footer") as g:
        g.text(640, 676, 700, "All four panels show real data from KIC 9651234", size=14, color=MUTED, align="center")
    s.save(project / "svg_output" / "05_pipeline.svg")
