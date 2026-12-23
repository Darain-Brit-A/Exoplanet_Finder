from deck_common import *
def build():
    s = page()
    with s.group("title") as g:
        y = g.text(L, 52, W, "Only 23% of these signals are planet candidates", size=TITLE, color=INK, weight="bold")
        g.text(L, y + 6, 900, "15,737 Kepler signals labelled by NASA", size=SUB, color=MUTED)
    data = [("pc", 3600, BLUE, WHITE, "Planet candidates", "The dip looks like a planet crossing its star.", 236),
            ("afp", 9596, SKY, INK, "Astrophysical false positives", "Real dips with another cause, mostly two stars eclipsing each other.", 520),
            ("ntp", 2541, GRID, INK, "Noise", "No real crossing.", 183)]
    x = L
    for key, n, fill, ink, name, text, w in data:
        bw = W * n / 15737
        with s.group("signals-" + key) as g:
            g.rect(x, 220, bw - 4, 150, fill=fill)
            g.text(x + 20, 220, bw - 30, f"{n:,}", size=44, color=ink, weight="bold", valign="middle", box_h=150)
            y = g.text(x, 392, w, name, size=22, color=INK, weight="bold")
            g.text(x, y + 6, w, text, size=20, color=MUTED)
        x += bw
    with s.group("task") as g:
        g.text(L, 572, 1000, "Our task: rank the signals, so people check the likely planets first.", size=SUB, color=INK)
    footer(s, 2)
    s.save(project / "svg_output" / "02_problem.svg")
