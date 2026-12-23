"""Creates Exoplanet_Finder_Code.pdf: a printable, syntax-highlighted listing of all project code.

Content: every code cell of Exoplanet_Finder_Final.ipynb (grouped under its section heading),
followed by app.py. Rendered to PDF with headless Google Chrome.
"""
import html
import os
import re
import subprocess

import nbformat
from pygments import highlight
from pygments.formatters import HtmlFormatter
from IPython.lib.lexers import IPython3Lexer as PythonLexer   # understands !shell lines

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(ROOT, "Exoplanet_Finder_Final.ipynb")
HTML_OUT = os.path.join(ROOT, "src", "_code_listing.html")
PDF_OUT = os.path.join(ROOT, "Exoplanet_Finder_Code.pdf")
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

fmt = HtmlFormatter(style="friendly", nowrap=False, linenos="inline", cssclass="hl")


def block(src):
    # IPython shell lines (!pip ...) are not Python; pygments handles them fine as text.
    return highlight(src, PythonLexer(), fmt)


nb = nbformat.read(NB, 4)
sections, current, cell_no = [], None, 0
for c in nb.cells:
    if c.cell_type == "markdown":
        m = re.search(r"^(#{1,3})\s+(.*)$", c.source, re.M)
        if m and m.group(1) in ("#", "##"):
            title = re.sub(r"[*`]", "", m.group(2)).strip()
            if title.startswith("🔭"):
                title = "Setup"
            current = {"title": title, "cells": []}
            sections.append(current)
        elif m and current is not None and m.group(1) == "###":
            current["cells"].append(("sub", re.sub(r"[*`]", "", m.group(2)).strip()))
    elif c.cell_type == "code":
        if current is None:
            current = {"title": "Setup", "cells": []}; sections.append(current)
        cell_no += 1
        current["cells"].append(("code", cell_no, c.source))

# merge empty / duplicate sections
sections = [s for s in sections if any(k[0] == "code" for k in s["cells"])]

app_src = open(os.path.join(ROOT, "app.py"), encoding="utf-8").read()
n_lines = sum(len(k[2].splitlines()) for s in sections for k in s["cells"] if k[0] == "code")

EXTRA = [("final_model.py", "Final model"), ("evidence.py", "Measurements for the final model"), ("find_dip.py", "Dip search"), ("fair_checks.py", "Fair comparisons")]
clean = lambda t: re.sub(r'^\d+(\.\d+)?\.?\s*', '', t)
toc = "".join(f"<li>{html.escape(clean(s['title']))}</li>" for s in sections) + "<li>Appendix — Streamlit demo app (app.py)</li>" + "".join(f"<li>Appendix — {t} (src/{f})</li>" for f, t in EXTRA)
body = []
for i, s in enumerate(sections, 1):
    body.append(f"<h2>{i}. {html.escape(clean(s['title']))}</h2>")
    for k in s["cells"]:
        if k[0] == "sub":
            body.append(f"<h3>{html.escape(k[1])}</h3>")
        else:
            body.append(f"<div class='cell'><div class='lbl'>In [{k[1]}]</div>{block(k[2])}</div>")
body.append("<h2 class='newpage'>Appendix — Streamlit demo app (<code>app.py</code>)</h2>")
body.append(f"<div class='cell'>{block(app_src)}</div>")
for f, t in EXTRA:
    body.append(f"<h2 class='newpage'>Appendix — {t} (<code>src/{f}</code>)</h2>")
    body.append(f"<div class='cell'>{block(open(os.path.join(ROOT, 'src', f), encoding='utf-8').read())}</div>")

page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Exoplanet Finder — Source Code</title>
<style>
@page {{ size: A4; margin: 16mm 14mm 16mm 14mm; }}
body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #111; }}
.cover {{ height: 255mm; display: flex; flex-direction: column; justify-content: center; text-align: center; page-break-after: always; }}
.cover h1 {{ font-size: 30pt; margin: 0 0 6mm; }}
.cover .sub {{ font-size: 14pt; color: #444; margin-bottom: 14mm; }}
.cover table {{ margin: 0 auto; font-size: 11pt; border-collapse: collapse; }}
.cover td {{ padding: 2mm 5mm; text-align: left; }}
.toc {{ page-break-after: always; }}
.toc li {{ margin: 2mm 0; font-size: 12pt; }}
h2 {{ font-size: 15pt; border-bottom: 2px solid #2a7de1; padding-bottom: 1.5mm; margin-top: 9mm; page-break-after: avoid; }}
h3 {{ font-size: 11.5pt; color: #2a7de1; margin: 5mm 0 2mm; page-break-after: avoid; }}
.newpage {{ page-break-before: always; }}
.cell {{ margin: 0 0 4mm; }}
.lbl {{ font-family: Consolas, monospace; font-size: 8pt; color: #2a7de1; margin-bottom: 1mm; }}
.hl {{ border: 1px solid #ccd; border-left: 3px solid #2a7de1; background: #f7f9fc !important; padding: 2mm 3mm; }}
.hl pre {{ margin: 0; font-family: Consolas, 'Courier New', monospace; font-size: 8pt; line-height: 1.35;
           white-space: pre-wrap; word-break: break-word; }}
.hl .linenos {{ color: #999; padding-right: 2mm; user-select: none; }}
* {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
{fmt.get_style_defs('.hl')}
</style></head><body>
<div class="cover">
  <h1>Deep Learning Exoplanet Finder</h1>
  <div class="sub">Detecting planets from starlight with a 1D CNN<br>CIA 1 · Component 1 — Source Code Listing</div>
  <table>
    <tr><td>Abel Alexander</td><td>2462004</td></tr>
    <tr><td>Annmarie Vinish</td><td>2462041</td></tr>
    <tr><td>Darain Brit A.</td><td>2462060</td></tr>
    <tr><td>Praveen Kumar Reddy</td><td>2462066</td></tr>
  </table>
  <p style="margin-top:14mm;color:#555;font-size:10.5pt">Notebook: Exoplanet_Finder_Final.ipynb ({cell_no} code cells, {n_lines} lines) · App: app.py ({len(app_src.splitlines())} lines)<br>
  Data: NASA Exoplanet Archive (Kepler DR24 TCE table + labels) · MAST Kepler light curves</p>
</div>
<div class="toc"><h2>Contents</h2><ol>{toc}</ol></div>
{''.join(body)}
</body></html>"""

with open(HTML_OUT, "w", encoding="utf-8") as f:
    f.write(page)

subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={PDF_OUT}", "file:///" + HTML_OUT.replace("\\", "/")],
               check=True, capture_output=True, timeout=120)
print("PDF written:", PDF_OUT, os.path.getsize(PDF_OUT) // 1024, "KB")
