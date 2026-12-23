from deck_common import *
def build():
    s = page()
    with s.group("title") as g:
        y = g.text(L, 52, W, "Fewer false alarms than BLS and a simple model", size=TITLE, color=INK, weight="bold")
        g.text(L, y + 2, 1000, "210 test signals: 102 planet candidates and 108 false positives", size=22, color=MUTED)
    s.chart("false-alarms", dict(type="grouped_bar_chart", frame=[L, 170, 730, 480], font_size=17,
        categories=["Eclipsing stars and similar", "Noise"], labels="all", theme={**CHART, "palette": [GREY, GOLD, SKY, BLUE]},
        series=[dict(name="BLS signal strength", values=[52, 8]), dict(name="Simple model", values=[22, 1]), dict(name="Proposed CNN", values=[18, 2]), dict(name="Dual-view CNN", values=[15, 1])]))
    with s.group("fewer") as g:
        y = g.text(860, 190, 348, "60, 23, 16", size=52, color=BLUE, weight="bold")
        y = g.text(860, y + 2, 348, "false alarms for BLS, a simple model (logistic regression on 11 measurements) and our dual-view CNN", size=BODY, color=INK)
    with s.group("kept") as g:
        y = g.text(860, 420, 348, "BLS is easy to beat", size=26, color=INK, weight="bold")
        g.text(860, y + 2, 348, "It measures how strong a dip is, and Kepler had already found every dip here. The CNN finds 94 of the 102 candidates; the other two find 96.", size=BODY, color=INK)
    footer(s, 7)
    s.save(project / "svg_output" / "07_false_alarms.svg")
