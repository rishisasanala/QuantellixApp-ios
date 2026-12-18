"""Create shareable reports from the current analysis."""
from base64 import b64decode
from io import BytesIO
from html import unescape
import re
from textwrap import wrap


def _report_rows(data, depth=0):
    if isinstance(data, dict):
        items = data.items()
    else:
        items = ((f"Item {index}", item) for index, item in enumerate(data, 1))
    for name, value in items:
        label = str(name).replace("_", " ")
        label = label[:1].upper() + label[1:]
        if isinstance(value, (dict, list, tuple)):
            if value:
                yield label, depth, True
                yield from _report_rows(value, depth + 1)
        elif value is not None:
            clean = unescape(re.sub(r"<[^>]*>", " ", str(value)))
            yield f"{label}: {' '.join(clean.split())}", depth, False


def dashboard_pdf(report):
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib import lines as mpl_lines
    from matplotlib.figure import Figure
    from matplotlib.image import imread

    with BytesIO() as output:
        with PdfPages(output) as pdf:
            for section, payload in report.items():
                data = {key: value for key, value in payload.items()
                        if key not in {"png", "charts"} and not (section == "Predictions" and key == "rows")}
                lines = []
                for text, depth, is_heading in _report_rows(data):
                    indent = min(depth, 4)
                    for line in wrap(text, width=95 - 5 * indent):
                        lines.append((line, indent, is_heading))
                for start in range(0, len(lines), 44):
                    page = Figure(figsize=(8.27, 11.69), facecolor="white")
                    page.text(.07, .955, "SRIYAAI  /  ANALYSIS REPORT", size=9, color="#2457CA", weight="bold")
                    page.text(.07, .91, section, size=24, color="#12284B", weight="bold")
                    page.add_artist(mpl_lines.Line2D([.07, .93], [.887, .887],
                                                           transform=page.transFigure, color="#CBDCFA"))
                    for row, (line, indent, is_heading) in enumerate(lines[start:start + 44]):
                        page.text(.07 + .026 * indent, .862 - .018 * row, line, va="top",
                                  color="#12284B" if is_heading else "#344760",
                                  weight="bold" if is_heading else "normal", size=9, parse_math=False)
                    page.text(.93, .035, str(pdf.get_pagecount() + 1), ha="right", color="#526581", size=9)
                    pdf.savefig(page)
                charts = payload.get("charts", [])
                if payload.get("png"):
                    charts = [{"title": section, "png": payload["png"]}, *charts]
                for chart in charts:
                    page = Figure(figsize=(11.69, 8.27))
                    axis = page.add_axes([.05, .06, .9, .84])
                    axis.imshow(imread(BytesIO(b64decode(chart["png"])), format="png"))
                    axis.set_axis_off()
                    page.suptitle(chart["title"], fontsize=16, parse_math=False)
                    pdf.savefig(page)
        return output.getvalue()
