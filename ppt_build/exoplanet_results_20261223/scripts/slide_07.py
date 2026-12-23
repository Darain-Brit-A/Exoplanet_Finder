from deck_common import *
def build():
    s = page()
    with s.group("title") as g:
        y = g.text(L, 52, W, "The CNN cuts false alarms from 60 to 16", size=44, color=INK, weight="bold")
        g.text(L, y + 2, 1000, "210 test signals: 102 planet candidates and 108 false positives", size=22, color=MUTED)
    s.chart("false-alarms", dict(type="grouped_bar_chart", frame=[L, 170, 730, 480], font_size=17,
        categories=["Eclipsing stars and similar", "Noise"], labels="all", theme={**CHART, "palette": [GREY, SKY, BLUE]},
        series=[dict(name="BLS baseline", values=[52, 8]), dict(name="Proposed CNN", values=[18, 2]), dict(name="Dual-view CNN", values=[15, 1])]))
    with s.group("fewer") as g:
        y = g.text(860, 190, 348, "73% fewer", size=52, color=BLUE, weight="bold")
        y = g.text(860, y + 2, 348, "signals wrongly flagged as planets than with BLS, the classical method", size=BODY, color=INK)
    with s.group("kept") as g:
        y = g.text(860, 410, 348, "94 of 102", size=40, color=INK, weight="bold")
        g.text(860, y + 2, 348, "planet candidates still found. BLS finds 96, but by flagging far more signals.", size=BODY, color=INK)
    footer(s, 7)
    s.save(project / "svg_output" / "07_false_alarms.svg")
