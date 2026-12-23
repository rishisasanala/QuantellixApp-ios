"""Export the content rendered by the report views."""
from io import BytesIO
from textwrap import wrap

import flet as ft


def _report_blocks(control, depth=0):
    if control is None or not control.visible:
        return
    if isinstance(control, ft.Text):
        value = control.value or "".join(span.text or "" for span in (control.spans or []))
        if value.strip():
            yield ("text", value, depth, control.weight == ft.FontWeight.BOLD)
    elif isinstance(control, ft.Image) and isinstance(control.src, bytes):
        yield ("image", control.src, control.semantics_label or "Chart", False)
    elif isinstance(control, (ft.ExpansionTile, ft.ListTile)):
        yield from _report_blocks(control.title, depth)
        yield from _report_blocks(control.subtitle, depth + 1)
        for child in getattr(control, "controls", []):
            yield from _report_blocks(child, depth + 1)
    elif isinstance(control, ft.Container):
        yield from _report_blocks(control.content, depth)
    elif isinstance(control, (ft.Column, ft.Row, ft.ResponsiveRow)):
        if isinstance(control, ft.Row) and len(control.controls) == 2:
            left, right = control.controls
            if all(isinstance(item, ft.Text) and item.visible and item.value for item in (left, right)):
                yield ("text", f"{left.value}  ·  {right.value}", depth, False)
                return
        for child in control.controls:
            yield from _report_blocks(child, depth)


def dashboard_pdf(report_views):
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    from matplotlib.image import imread

    with BytesIO() as output:
        with PdfPages(output) as pdf:
            for section, view in report_views.items():
                lines = []

                def save_text_page():
                    if not lines:
                        return
                    page = Figure(figsize=(8.27, 11.69), facecolor="white")
                    page.text(.07, .955, "SRIYAAI  /  ANALYSIS REPORT", size=9,
                              color="#2457CA", weight="bold")
                    page.text(.07, .91, section, size=24, color="#12284B", weight="bold")
                    for row, (line, indent, bold) in enumerate(lines):
                        page.text(.07 + .025 * indent, .865 - .018 * row, line, va="top",
                                  color="#12284B" if bold else "#344760",
                                  weight="bold" if bold else "normal", size=9, parse_math=False)
                    page.text(.93, .035, str(pdf.get_pagecount() + 1), ha="right",
                              color="#526581", size=9)
                    pdf.savefig(page)
                    lines.clear()

                for kind, value, detail, bold in _report_blocks(view):
                    if kind == "image":
                        save_text_page()
                        page = Figure(figsize=(11.69, 8.27))
                        axis = page.add_axes([.05, .06, .9, .84])
                        axis.imshow(imread(BytesIO(value), format="png"))
                        axis.set_axis_off()
                        page.suptitle(detail, fontsize=16, parse_math=False)
                        pdf.savefig(page)
                        continue
                    if value.casefold() == section.casefold() and not lines:
                        continue
                    indent = min(detail, 4)
                    for paragraph in value.splitlines():
                        wrapped = wrap(paragraph, width=85 - 5 * indent)
                        if bold and len(lines) + len(wrapped) >= 44:
                            save_text_page()
                        for line in wrapped:
                            if len(lines) == 44:
                                save_text_page()
                            lines.append((line, indent, bold))
                save_text_page()
        return output.getvalue()
