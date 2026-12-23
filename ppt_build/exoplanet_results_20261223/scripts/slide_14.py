from deck_common import *
def build():
    s = page("closing", NAVY)
    with s.group("star") as g:
        star(s, g, 1040, 360, 300)
    with s.group("planet") as g:
        g.circle(815, 360, 30, fill=NAVY)
    with s.group("takeaway") as g:
        y = g.text(L, 190, 600, "The CNN makes the first check. People make the final one.", size=46, color=WHITE, weight="bold")
        y = g.text(L, y + 24, 560, "73% fewer false alarms than BLS, with 94 of 102 planet candidates still found.", size=24, color=MIST)
        g.text(L, y + 48, 560, "Questions?", size=34, color=GOLD, weight="bold")
    s.save(project / "svg_output" / "14_closing.svg")
