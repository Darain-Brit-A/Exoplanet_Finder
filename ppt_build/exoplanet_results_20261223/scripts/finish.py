"""Copy the newest export to the project folder, with the percentage axis ending at 100%."""
from pathlib import Path
from pptx import Presentation
root = Path(__file__).resolve().parents[1]
src = max((root / "exports").glob("*.pptx"), key=lambda p: p.stat().st_mtime)
p = Presentation(src)
for h in p.slides[8].shapes:
    if h.has_chart: h.chart.value_axis.maximum_scale = 100
p.save(root.parents[1] / "Exoplanet_Finder_Results.pptx"); print("saved from", src.name)
