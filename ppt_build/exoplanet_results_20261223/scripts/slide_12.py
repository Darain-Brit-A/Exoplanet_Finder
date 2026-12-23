from deck_common import *
def build():
    s = page()
    with s.group("title") as g:
        g.text(L, 52, 400, "You can check your own signal in the web app", size=TITLE, color=INK, weight="bold")
    with s.group("steps") as g:
        y = 270
        for t in ("Upload a light curve, or type in its measurements", "No orbit? The app can search for the dip", "See the score, and the reasons behind it"):
            y = g.text(L, y, 370, t, size=BODY, color=INK) + 22
    with s.group("screenshot") as g:
        g.photo(490, 100, 718, 491, "24_app_check_light_curve.jpg", crop=(.075, .07, .85, .93), alt="The web app scoring KIC 9651234")
        g.rect(490, 100, 718, 491, fill="none", stroke=GRID, stroke_width=1)
        g.text(490, 602, 700, "The app scoring our example star, KIC 9651234", size=NOTE, color=MUTED)
    footer(s, 12)
    s.save(project / "svg_output" / "12_app.svg")
