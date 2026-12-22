"""Creates Model_Training_Code.pdf: a plain, printable listing of model_training.py with line numbers."""
import os
import subprocess

from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP, OUT = os.path.join(ROOT, "src", "_train.html"), os.path.join(ROOT, "Model_Training_Code.pdf")
CHROME = os.path.join(os.environ.get("ProgramFiles", r"C:\\Program Files"), "Google", "Chrome", "Application", "chrome.exe")
fmt = HtmlFormatter(style="friendly", linenos="inline", cssclass="hl")
code = open(os.path.join(ROOT, "model_training.py"), encoding="utf-8").read()
css = """@page { size: A4; margin: 14mm } .hl { background: #fff !important }
.hl pre { margin: 0; font: 9pt/1.38 Consolas, monospace; white-space: pre-wrap }
.hl .linenos { color: #999; padding-right: 2mm } * { print-color-adjust: exact }"""
with open(TMP, "w", encoding="utf-8") as f:
    f.write(f"<!doctype html><meta charset='utf-8'><style>{css}{fmt.get_style_defs('.hl')}</style>{highlight(code, PythonLexer(), fmt)}")
subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--print-to-pdf=" + OUT,
                "file:///" + TMP.replace(os.sep, "/")], check=True, capture_output=True, timeout=120)
os.remove(TMP)
print("PDF:", OUT)
