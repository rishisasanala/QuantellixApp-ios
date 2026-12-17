"""Create shareable reports from the current analysis."""
from base64 import b64decode
from io import BytesIO
import json
from textwrap import wrap


def dashboard_pdf(report):
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    from matplotlib.image import imread

    with BytesIO() as output:
        with PdfPages(output) as pdf:
            for section, payload in report.items():
                data = {key: value for key, value in payload.items() if key not in {"png", "charts"}}
                if data:
                    lines = [
                        line
                        for raw in json.dumps(data, ensure_ascii=False, indent=2, default=str).splitlines()
                        for line in (wrap(raw, width=95, subsequent_indent="  ") or [""])
                    ]
                    for start in range(0, len(lines), 46):
                        page = Figure(figsize=(8.27, 11.69))
                        page.text(.07, .94, f"SriyaAi | {section}", size=18, weight="bold")
                        page.text(.07, .89, "\n".join(lines[start:start + 46]), va="top",
                                  fontfamily="monospace", fontsize=8, linespacing=1.45, parse_math=False)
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
