from deck_common import *
def build():
    s = page()
    with s.group("title") as g:
        g.text(L, 52, W, "The dual-view CNN leads, but a simple model is close", size=TITLE, color=INK, weight="bold")
    X, Y, WW, HH = 380, 142, 760, 250
    fx = lambda v: X + (v - .5) / .5 * WW
    with s.group("auc-axis") as g:
        g.plot_area(X, Y, WW, HH)
        g.text(X, 108, 700, "ROC-AUC with 95% interval", size=18, color=MUTED)
        for v in (.5, .6, .7, .8, .9, 1.0):
            g.line(fx(v), Y, fx(v), Y + HH, stroke=GRID, stroke_width=1)
            g.text(fx(v), Y + HH + 6, 60, f"{v:.1f}", size=NOTE, color=MUTED, align="center")
        g.text(X, Y + HH + 30, 200, "Guessing", size=NOTE, color=MUTED)
        g.text(X + WW, Y + HH + 30, 200, "Perfect", size=NOTE, color=MUTED, align="right")
    for i, (key, name, v, a, b, col) in enumerate((("dual", "Dual-view CNN", .952, .921, .978, BLUE), ("simple", "Simple model", .926, .888, .960, GOLD), ("proposed", "Proposed CNN", .883, .834, .929, SKY), ("rule", "Duration ÷ orbit", .846, .789, .899, GREY), ("bls", "BLS signal strength", .671, .586, .746, GREY))):
        y = Y + 26 + i * 49
        with s.group("auc-" + key) as g:
            g.text(X - 24, y - 15, 290, name, size=20, color=INK, align="right", weight="bold" if i == 0 else "normal")
            g.line(fx(a), y, fx(b), y, stroke=col, stroke_width=6, cap="round")
            g.circle(fx(v), y, 10, fill=col)
            g.text(fx(a) - 14, y - 14, 80, f"{v:.3f}", size=19, color=INK, weight="bold", align="right")
    with s.group("simple-note") as g:
        y = g.text(L, 470, 520, "One division gets far", size=24, color=INK, weight="bold")
        g.text(L, y + 4, 510, "Dividing the dip's duration by the orbit, with no training, scores 0.846. Planets with long orbits give relatively short dips.", size=20, color=INK)
    with s.group("meaning") as g:
        y = g.text(660, 470, 548, "The second view helps", size=24, color=INK, weight="bold")
        g.text(660, y + 4, 540, "We trained both CNNs five times on the 1,190 other stars. The dual view won by 0.02 on average (95% interval 0.01 to 0.04).", size=20, color=INK)
    footer(s, 8)
    s.save(project / "svg_output" / "08_ranking.svg")
