from deck_common import *
def build():
    s = page()
    with s.group("title") as g:
        g.text(L, 52, W, "On NASA's measurements, our MLP ties with XGBoost", size=TITLE, color=INK, weight="bold")
    with s.group("auc") as g:
        y = g.text(L, 160, 330, "0.973", size=72, color=BLUE, weight="bold")
        y = g.text(L, y, 340, "ROC-AUC for both our MLP and XGBoost", size=BODY, color=INK)
        y = g.text(L, y + 14, 340, "Random forest: 0.970\nLogistic regression: 0.940", size=20, color=MUTED)
    with s.group("lesson") as g:
        g.text(L, 460, 350, "The MLP finds the most planets, but the tree models raise fewer false alarms. The CNN needs only three: the dip's orbit, time and duration.", size=20, color=INK)
    s.chart("catalogue-models", dict(type="grouped_bar_chart", frame=[470, 140, 738, 500], font_size=17, labels="all", unit="%",
        categories=["MLP", "XGBoost", "Random forest", "Logistic regr."], theme={**CHART, "palette": [BLUE, SKY]},
        series=[dict(name="Precision", values=[72, 78, 80, 62]), dict(name="Recall", values=[96, 93, 90, 95])]))
    footer(s, 9)
    with s.group("source", role="footer") as g:
        g.text(640, 676, 700, "2,307 test signals from the NASA catalogue", size=14, color=MUTED, align="center")
    s.save(project / "svg_output" / "09_catalogue.svg")
