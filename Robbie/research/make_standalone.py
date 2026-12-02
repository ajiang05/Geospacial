"""Inline plotly.js into reports/dashboard.html so the file works offline / when shared.

usage: python research/make_standalone.py [extra_copy_path]
"""
import re
import shutil
import sys
from pathlib import Path

from plotly.offline import get_plotlyjs

src = Path("reports/dashboard.html")
dst = Path("reports/dashboard_standalone.html")
doc = src.read_text(encoding="utf-8")
tag = re.search(r'<script src="https://cdn\.plot\.ly/plotly-[^"]+"[^>]*></script>', doc)
assert tag, "CDN script tag not found"
doc = doc.replace(tag.group(0), "<script>" + get_plotlyjs() + "</script>")
assert "cdn.plot.ly/plotly-" not in doc.split("</head>")[0]
dst.write_text(doc, encoding="utf-8")
print(dst, f"{dst.stat().st_size / 1e6:.1f} MB")
for extra in sys.argv[1:]:
    shutil.copyfile(dst, extra)
    print("copied to", extra)
