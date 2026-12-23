import csv
from deck_common import *
ROOT = project.parents[1]
def build():
    cv = {r["model"]: float(r["ROC_AUC"]) for r in csv.DictReader(open(ROOT / "screenshots" / "repeat_runs.csv"))}
    best = json.loads((ROOT / "data" / "final_model_result.json").read_text())
    s = page()
    with s.group("title") as g:
        g.text(L, 52, W, "Adding measurements makes the CNN better", size=TITLE, color=INK, weight="bold")
    X, WW = 470, 560
    fx = lambda v: X + (v - .92) / .04 * WW
    with s.group("axis") as g:
        g.text(X, 118, 700, "ROC-AUC on 1,190 stars, each scored by a version that never saw it", size=18, color=MUTED)
        for v in (.92, .93, .94, .95, .96):
            g.line(fx(v), 160, fx(v), 372, stroke=GRID, stroke_width=1)
            g.text(fx(v), 378, 70, f"{v:.2f}", size=NOTE, color=MUTED, align="center")
    for i, (key, name, sub, v, col) in enumerate((("final", "Final model", "average of the two", cv["Five CNNs + trees"], BLUE),
            ("trees", "Boosted trees", "read the measurements", cv["Trees on measurements"], SKY), ("cnn", "Five CNNs, averaged", "read the shape", cv["Five dual-view CNNs, averaged"], SKY))):
        y = 194 + i * 72
        with s.group("row-" + key) as g:
            g.text(X - 26, y - 25, 330, name, size=21, color=INK, weight="bold" if i == 0 else "normal", align="right")
            g.text(X - 26, y + 3, 330, sub, size=NOTE, color=MUTED, align="right")
            g.circle(fx(v), y, 11, fill=col)
            g.text(fx(v) + 22, y - 14, 90, f"{v:.3f}", size=20, color=INK, weight="bold")
    with s.group("rule") as g:
        g.line(L, 430, R, 430, stroke=GRID, stroke_width=1)
    with s.group("why") as g:
        y = g.text(L, 456, 520, "Why it helps", size=24, color=INK, weight="bold")
        g.text(L, y + 6, 510, "The CNN sees every dip at the same depth. The trees add its real depth, the orbit, and any second dip, a sign of two eclipsing stars.", size=20, color=INK)
    with s.group("test") as g:
        y = g.text(660, 456, 548, "It clearly beats the simple model", size=24, color=INK, weight="bold")
        found = round(best["Recall"] * 102)
        g.text(660, y + 6, 540, f"On the 210 test stars: ROC-AUC {best['ROC_AUC']:.3f} against 0.926. It finds {found} of 102 candidates with {int(best['False alarms'])} false alarms. Its lead over the single CNN (0.952, 16 false alarms) is not certain.", size=20, color=INK)
    footer(s, 10)
    s.save(project / "svg_output" / "10_final_model.svg")
