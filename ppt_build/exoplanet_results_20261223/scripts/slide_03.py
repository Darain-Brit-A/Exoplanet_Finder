from deck_common import *
def build():
    s = page()
    X, Y, WW, HH = 150, 150, 660, 430
    lo, hi = -1150, 450
    fx = lambda h: X + (h + 12.4) / 24.8 * WW
    fy = lambda p: Y + (hi - p) / (hi - lo) * HH
    with s.group("title") as g:
        g.text(L, 52, W, "A planet leaves a small dip that repeats every orbit", size=TITLE, color=INK, weight="bold")
    with s.group("axes") as g:
        g.plot_area(X, Y, WW, HH)
        for p in (0, -500, -1000):
            g.line(X, fy(p), X + WW, fy(p), stroke=GRID, stroke_width=1)
            g.text(X - 12, fy(p) - 12, 70, f"{p / 1e4:.2f}%".replace("-", "\u2212"), size=NOTE, color=MUTED, align="right")
        for h in (-12, -6, 0, 6, 12):
            g.text(fx(h), Y + HH + 8, 60, str(h).replace("-", "\u2212"), size=NOTE, color=MUTED, align="center")
        g.text(X + WW / 2, Y + HH + 34, 420, "Hours from the middle of the dip", size=NOTE, color=MUTED, align="center")
        g.text(X, 118, 500, "Change in the star's brightness", size=NOTE, color=MUTED)
    with s.group("readings") as g:
        for h, p in FIG["pts"]:
            g.circle(round(fx(h), 1), round(fy(p), 1), 2.6, fill="#B9C5D6")
    with s.group("median-curve") as g:
        g.path("M" + " L".join(f"{fx(h):.1f} {fy(p):.1f}" for h, p in FIG["med"]), fill="none", stroke=BLUE, stroke_width=4, join="round")
    rows = [("Depth", "0.09%", "How much light the planet blocks"), ("Duration", "6.2 hours", "How long it takes to cross"),
            ("Period", "96.9 days", "One orbit, until the next dip")]
    y = 150
    for k, v, t in rows:
        with s.group("fact-" + k.lower()) as g:
            a = g.text(880, y, 328, k, size=BODY, color=MUTED)
            a = g.text(880, a, 328, v, size=40, color=INK, weight="bold")
            a = g.text(880, a + 2, 328, t, size=20, color=INK)
        y = a + 26
    footer(s, 3)
    with s.group("source", role="footer") as g:
        g.text(640, 676, 700, "Kepler star KIC 9651234, four dips laid on top of each other", size=14, color=MUTED, align="center")
    s.save(project / "svg_output" / "03_transit.svg")
