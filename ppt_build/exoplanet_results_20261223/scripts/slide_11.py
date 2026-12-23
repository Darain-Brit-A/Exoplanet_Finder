from deck_common import *
def build():
    s = page()
    with s.group("title") as g:
        g.text(L, 52, W, "What the dual-view CNN still gets wrong", size=TITLE, color=INK, weight="bold")
    def dots(g, y, total, wrong, col, bad):
        for i in range(total):
            c, r = i % 27, i // 27
            g.circle(L + 9 + c * 23, y + 9 + r * 23, 8, fill=bad if i >= total - wrong else col)
    with s.group("planets") as g:
        y = g.text(L, 134, 640, "102 planet candidates", size=24, color=INK, weight="bold")
        g.text(L, y, 640, spans=[("94 found, ", {"fill": BLUE}), ("8 missed", {"fill": RUST, "weight": "bold"})], size=20, color=INK)
        dots(g, 210, 102, 8, BLUE, RUST)
    with s.group("false-positives") as g:
        y = g.text(L, 352, 640, "108 false positives", size=24, color=INK, weight="bold")
        g.text(L, y, 640, spans=[("92 rejected, ", {"fill": MUTED}), ("16 wrongly flagged", {"fill": RUST, "weight": "bold"})], size=20, color=INK)
        dots(g, 428, 108, 16, "#B9C5D6", RUST)
    with s.group("cause") as g:
        g.text(L, 562, 620, "15 of the 16 are eclipsing stars or similar, so the dip is real.", size=20, color=INK)
    y = 134
    for key, h, t in (("rare", "Planets are rarer in practice", "Half of our test signals are planet candidates. In the full catalogue it is 23%, so expect lower precision."),
                      ("small", "The test set is small", "With 210 signals, a few different stars would shift the numbers."),
                      ("confirm", "A score is not a discovery", "It says what to check first. Confirming a planet needs more observations.")):
        with s.group("limit-" + key) as g:
            a = g.text(780, y, 428, h, size=24, color=INK, weight="bold")
            a = g.text(780, a + 4, 428, t, size=20, color=MUTED)
        y = a + 30
    footer(s, 11)
    s.save(project / "svg_output" / "11_limits.svg")
