from deck_common import *
def build():
    s = page()
    with s.group("title") as g:
        g.text(L, 52, W, "It also ranks signals better", size=TITLE, color=INK, weight="bold")
    X, Y, WW, HH = 300, 160, 820, 230
    fx = lambda v: X + (v - .5) / .5 * WW
    with s.group("auc-axis") as g:
        g.plot_area(X, Y, WW, HH)
        g.text(X, 118, 700, "ROC-AUC with 95% interval", size=18, color=MUTED)
        for v in (.5, .6, .7, .8, .9, 1.0):
            g.line(fx(v), Y, fx(v), Y + HH, stroke=GRID, stroke_width=1)
            g.text(fx(v), Y + HH + 6, 60, f"{v:.1f}", size=NOTE, color=MUTED, align="center")
        g.text(X, Y + HH + 30, 200, "Guessing", size=NOTE, color=MUTED)
        g.text(X + WW, Y + HH + 30, 200, "Perfect", size=NOTE, color=MUTED, align="right")
    for i, (key, name, v, a, b, col) in enumerate((("dual", "Dual-view CNN", .952, .921, .978, BLUE), ("proposed", "Proposed CNN", .883, .834, .929, SKY), ("bls", "BLS baseline", .671, .586, .746, GREY))):
        y = Y + 44 + i * 74
        with s.group("auc-" + key) as g:
            g.text(X - 24, y - 15, 220, name, size=20, color=INK, align="right", weight="bold" if i == 0 else "normal")
            g.line(fx(a), y, fx(b), y, stroke=col, stroke_width=6, cap="round")
            g.circle(fx(v), y, 11, fill=col)
            g.text(fx(v), y - 42, 90, f"{v:.3f}", size=20, color=INK, weight="bold", align="center")
    s.table("metrics", dict(type="record_table", frame=[L, 462, 640, 184], font_size=17, headers=["Model", "Precision", "Recall", "F1"],
        rows=[["Dual-view CNN", "0.855", "0.922", "0.887"], ["Proposed CNN", "0.817", "0.873", "0.844"], ["BLS baseline", "0.615", "0.941", "0.744"]],
        theme=CHART))
    with s.group("meaning") as g:
        y = g.text(770, 470, 438, "The second view helps", size=24, color=INK, weight="bold")
        g.text(770, y + 4, 438, "It adds 0.03 to 0.11 to ROC-AUC over the proposed CNN (95% interval), so the gain is unlikely to be chance.", size=20, color=INK)
    footer(s, 8)
    s.save(project / "svg_output" / "08_ranking.svg")
