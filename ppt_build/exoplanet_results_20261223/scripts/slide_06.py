from deck_common import *
def build():
    s = page()
    with s.group("title") as g:
        g.text(L, 52, W, "Our CNN looks at the whole orbit and a close-up", size=TITLE, color=INK, weight="bold")
    def box(g, i, x, y, w, h, a, b, fill=PALE, ink=INK, sub=MUTED):
        g.rect(x, y, w, h, id=i, fill=fill)
        t = s.measure_text(a, w - 16, size=20)["height"] + s.measure_text(b, w - 16, size=17)["height"]
        yy = g.text(x + w / 2, y + (h - t) / 2, w - 16, a, size=20, color=ink, weight="bold", align="center")
        g.text(x + w / 2, yy, w - 16, b, size=17, color=sub, align="center")
    with s.group("network") as g:
        for i, y, series, n, name in (("in-g", 140, FIG["g"], 201, "Whole orbit, 201 values"), ("in-l", 330, FIG["l"], 61, "Close-up, 61 values")):
            g.rect(L, y, 210, 110, id=i, fill=WHITE, stroke=GRID, stroke_width=2)
            trace(g, list(range(n)), series, L + 14, y + 14, 182, 82, -1.05, .6, stroke=BLUE, stroke_width=2.5)
            g.text(L, y + 116, 260, name, size=18, color=MUTED)
        box(g, "tw-g", 360, 145, 240, 100, "3 conv blocks", "16, 32, 64 filters", SKY, INK, INK)
        box(g, "tw-l", 360, 335, 240, 100, "2 conv blocks", "16, 32 filters", SKY, INK, INK)
        box(g, "dense", 700, 225, 200, 130, "Dense layers", "128 then 64 units")
        box(g, "out", 988, 225, 220, 130, "Planet score", "0 to 1", NAVY, WHITE, MIST)
        for a, b, x1, y1, x2, y2, kind in (("in-g", "tw-g", 282, 195, 360, 195, "straightConnector1"), ("in-l", "tw-l", 282, 385, 360, 385, "straightConnector1"),
                                           ("dense", "out", 900, 290, 988, 290, "straightConnector1")):
            g.connector(kind, x1, y1, x2 - x1, 0, start_target=a + ":3", end_target=b + ":1", stroke=INK, stroke_width=2, marker_end="arrow")
        g.path("M600 195 H650 V268 H696", fill="none", stroke=INK, stroke_width=2, marker_end="arrow")
        g.path("M600 385 H650 V312 H696", fill="none", stroke=INK, stroke_width=2, marker_end="arrow")
    s.rule(L, 500, R, 500, width=1, stroke=GRID)
    with s.group("proposal-model") as g:
        y = g.text(L, 520, 500, "The CNN we proposed", size=24, color=INK, weight="bold")
        g.text(L, y + 4, 520, "Whole orbit only, 2 convolution layers, 103,169 weights", size=20, color=MUTED)
    with s.group("dual-model") as g:
        y = g.text(660, 520, 540, "The dual-view CNN we added", size=24, color=BLUE, weight="bold")
        g.text(660, y + 4, 540, "Both views, 10 convolution layers, 311,521 weights", size=20, color=MUTED)
    footer(s, 6)
    s.save(project / "svg_output" / "06_model.svg")
