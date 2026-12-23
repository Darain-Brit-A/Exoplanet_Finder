from deck_common import *
def build():
    s = page()
    with s.group("title") as g:
        g.text(L, 52, W, "We delivered the three things we proposed", size=TITLE, color=INK, weight="bold")
    rows = [("ranked", "A ranked candidate list", "All 210 test signals, ordered by planet score"),
            ("alarms", "Fewer false alarms than BLS", "Down from 60 to 16 with our dual-view CNN"),
            ("evidence", "Evidence a person can check", "The web app shows the dip, the light curve and the reasons for the score")]
    y = 138
    for k, a, b in rows:
        with s.group("aim-" + k) as g:
            g.text(L, y, 470, a, size=26, color=INK, weight="bold", valign="middle", box_h=96)
            g.text(580, y, 628, b, size=23, color=INK, valign="middle", box_h=96)
            g.line(L, y + 96, R, y + 96, stroke=GRID, stroke_width=1)
        y += 96
    with s.group("changes") as g:
        a = g.text(L, 462, 470, "What changed since the proposal", size=24, color=BLUE, weight="bold")
        g.text(580, 464, 628, "We used Kepler data only, not TESS. We added the close-up view, an MLP on NASA's measurements, and a final model that combines shape and measurements.", size=BODY, color=INK)
    footer(s, 13)
    s.save(project / "svg_output" / "13_goals.svg")
