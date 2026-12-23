from deck_common import *
def build():
    s = page("cover", NAVY)
    with s.group("star") as g:
        star(s, g, 940, 262, 190)
    with s.group("planet") as g:
        g.circle(940, 262, 19, fill=NAVY)
    with s.group("light-curve") as g:
        pts = [(940 + h * 21.5, 520 - p * 0.085) for h, p in FIG["med"]]
        g.path("M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts), fill="none", stroke=GOLD, stroke_width=4, join="round")
        g.text(940, 630, 520, "Real brightness of Kepler star KIC 9651234", size=NOTE, color=MIST, align="center")
    with s.group("title") as g:
        y = g.text(L, 150, 560, "Exoplanet Finder", size=66, color=WHITE, weight="bold")
        g.text(L, y + 16, 520, "Using a CNN to tell planet signals from false alarms", size=30, color=WHITE)
    with s.group("team") as g:
        y = g.text(L, 500, 520, "Deep Learning, CIA 1, Component 1", size=20, color=GOLD)
        g.text(L, y + 8, 540, "Abel Alexander (2462004)\nAnnmarie Vinish (2462041)\nDarain Brit A. (2462060)\nPraveen Kumae Reddy (2462066)", size=18, color=MIST)
    s.save(project / "svg_output" / "01_cover.svg")
