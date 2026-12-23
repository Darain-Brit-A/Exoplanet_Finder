from deck_common import *
def build():
    s = page()
    with s.group("title") as g:
        g.text(L, 52, W, "The test stars were never seen in training", size=TITLE, color=INK, weight="bold")
    x = L
    for key, n, share, fill, ink, name, use in (
            ("train", "6,905", .70, BLUE, WHITE, "Training", "The models learn from these"),
            ("val", "1,480", .15, SKY, INK, "Validation", "Choose the cut-offs"),
            ("test", "1,480", .15, GOLD, INK, "Test", "Used only for the final results")):
        w = W * share
        with s.group("split-" + key) as g:
            g.rect(x, 142, w - 4, 116, fill=fill)
            y = g.text(x + 16, 156, w - 28, name, size=22, color=ink, weight="bold")
            g.text(x + 16, y + 2, w - 28, n + " stars", size=22, color=ink)
            g.text(x, 268, w - 12, use, size=18, color=MUTED)
        x += w
    with s.group("why") as g:
        g.text(L, 342, 1060, "We split by star, not by signal. One star can have several signals, and seeing it in both training and test would make the results look better than they are. The bar shows the catalogue; the light curves are split the same way.", size=BODY, color=INK)
    s.rule(L, 474, R, 474, width=1, stroke=GRID)
    for key, x, n, t, u in (("catalogue", L, "15,737 signals", "21 measurements each, such as period and depth", "Used by the MLP"),
                            ("curves", 660, "1,400 light curves", "Half planet candidates, about a year of data per star", "Used by the CNNs")):
        with s.group("data-" + key) as g:
            y = g.text(x, 498, 540, n, size=34, color=INK, weight="bold")
            y = g.text(x, y + 4, 540, t, size=BODY, color=INK)
            g.text(x, y + 4, 540, u, size=BODY, color=MUTED)
    footer(s, 4)
    s.save(project / "svg_output" / "04_data_split.svg")
