"""Native Flet controls for the Sriya.AI analysis workspace."""
from base64 import b64decode
import math
import re

import flet as ft

INK = "#172640"
MUTED = "#526581"
TEAL = "#09695D"
SURFACE = "#FFFFFF"
BACKGROUND = "#EFF5F3"
LINE = "#DCE5F4"

TAB_DESCRIPTIONS = {
    "EDA": "Dataset shape, column types and missing values.",
    "Score": "Model performance and available SXI scores.",
    "Correlate": "Relationships between the inputs and the selected outcome.",
    "Decision Tree": "Model splits and the features that contribute most to this tree.",
    "Predictions": "Model performance on held-out data.",
    "Improve": "Recommended actions and supporting model drivers.",
    "Agentic": "Anomaly findings, drivers, downstream impact and QA.",
}


def panel(content, **kwargs):
    return ft.Container(
        content=content, bgcolor=SURFACE, border=ft.Border.all(1, LINE),
        border_radius=18, padding=16, **kwargs,
    )


def heading(text, size=22):
    return ft.Text(text, size=size, color=INK, weight=ft.FontWeight.BOLD)


def supporting(text):
    return ft.Text(text, color=MUTED, size=13)


def workflow_card(name, description, icon, accent, on_click):
    return panel(ft.Column([
        ft.Container(
            content=ft.Icon(icon, color="#2457CA", size=24),
            bgcolor=accent, border_radius=12, padding=10,
        ),
        heading(name),
        supporting(description),
        ft.Button(name, data=name, on_click=on_click),
    ], spacing=10), col={"xs": 12, "md": 6})


def label(key):
    if str(key).startswith(("Current ", "Target ")):
        return key
    return {
        "r2": "R²", "mae": "Mean absolute error", "rmse": "Root mean squared error",
        "current_sxi": "Current SXI", "target_sxi": "Target SXI", "baseline_kpi": "Baseline KPI",
        "qa": "QA checks",
    }.get(key, str(key).replace("_", " ").capitalize())


def scalar(value):
    if value is None:
        return "Unavailable"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        return f"{value:,.4g}" if math.isfinite(value) else "Unavailable"
    if isinstance(value, str):
        return re.sub(r"<[^>]+>", " ", value).strip()
    return str(value)


def metric_grid(values):
    return ft.ResponsiveRow(
        [
            panel(ft.Column([supporting(label(key)), heading(scalar(value), 19)], spacing=4),
                  col={"xs": 6, "md": 4})
            for key, value in values.items()
        ],
        spacing=8, run_spacing=8,
    )


def details(value):
    if isinstance(value, dict) and value:
        return ft.Column([
            ft.ExpansionTile(title=ft.Text(label(key)), controls=[details(item)])
            if isinstance(item, (dict, list, tuple))
            else ft.ListTile(title=ft.Text(label(key)), subtitle=ft.Text(scalar(item), selectable=True))
            for key, item in value.items()
        ], spacing=0)
    if isinstance(value, (list, tuple)) and value:
        return ft.Column([
            ft.ExpansionTile(
                title=ft.Text(
                    str(item.get("title") or item.get("name") or f"Item {index}")
                    if isinstance(item, dict) else f"Item {index}"
                ),
                controls=[details(item)],
            ) if isinstance(item, (dict, list, tuple)) else ft.Text(scalar(item), selectable=True)
            for index, item in enumerate(value, 1)
        ], spacing=6)
    return ft.Text("No values available." if isinstance(value, (dict, list, tuple)) else scalar(value),
                   color=MUTED, selectable=True)


def chart_view(png, title):
    image_bytes = b64decode(png)

    def open_chart(event):
        page = event.control.page
        viewer = ft.InteractiveViewer(
            content=ft.Image(src=image_bytes, fit=ft.BoxFit.CONTAIN, semantics_label=title),
            expand=True, min_scale=1, max_scale=8, pan_enabled=True, scale_enabled=True,
            boundary_margin=ft.Margin.all(32),
        )

        async def fit(_):
            await viewer.reset()

        async def zoom_in(_):
            await viewer.zoom(1.5)

        async def zoom_out(_):
            await viewer.zoom(1 / 1.5)

        page.show_dialog(ft.AlertDialog(
            title=ft.Text(title),
            inset_padding=ft.Padding.all(8),
            content_padding=ft.Padding.all(12),
            content=ft.Container(
                width=max(180, (page.width or 360) - 48),
                height=max(150, (page.height or 640) - 210),
                content=ft.Column([
                    supporting("Pinch with two fingers to zoom. Drag to move the chart."),
                    viewer,
                ]),
            ),
            actions=[
                ft.IconButton(ft.Icons.REMOVE, tooltip="Zoom out", on_click=zoom_out),
                ft.IconButton(ft.Icons.ADD, tooltip="Zoom in", on_click=zoom_in),
                ft.TextButton("Fit chart", on_click=fit),
                ft.TextButton("Done", on_click=lambda _: page.pop_dialog()),
            ],
        ))

    return ft.Column([
        ft.Container(
            content=ft.Image(src=image_bytes, height=230, fit=ft.BoxFit.CONTAIN, semantics_label=title),
            on_click=open_chart,
        ),
        ft.TextButton("Open zoomable chart", icon=ft.Icons.OPEN_IN_FULL, on_click=open_chart),
    ], spacing=4)


def result_view(tab, payload):
    controls = [heading(tab), supporting(TAB_DESCRIPTIONS[tab])]
    if tab == "Agentic" and isinstance(payload, dict):
        controls += [heading("Analysis provider", 16), supporting(payload["analysis_source"])]
        for title, text in payload.get("executive_findings", {}).items():
            controls.append(panel(ft.Column([heading(title, 17), ft.Text(scalar(text), selectable=True)])))
        controls.append(details({key: value for key, value in payload.items()
                                 if key not in {"analysis_source", "executive_findings"}}))
    elif tab in {"Correlate", "Decision Tree"}:
        if payload.get("png"):
            if tab == "Correlate":
                controls = []
            controls.append(chart_view(payload["png"], tab))
        else:
            controls.append(supporting("This run did not produce a chart for this view."))
        if tab == "Decision Tree":
            if payload.get("features"):
                controls.append(heading("Top 5 features", 18))
                controls.extend(ft.Row([ft.Text(name, expand=True), ft.Text(f"{weight:g}%")])
                                for name, weight in payload["features"])
            for node in payload.get("descriptions", []):
                controls.append(panel(ft.Column([
                    heading(f"{node['name']} · {node['importance']}", 16),
                    heading("Business insight", 13), ft.Text(scalar(node["insight"]), selectable=True),
                    heading("Recommendation", 13), ft.Text(scalar(node["recommendation"]), selectable=True),
                ], spacing=6)))
    elif tab == "Predictions":
        metrics = payload["metrics"]
        fields = (
            (("F1 score", "f1_score"), ("Precision (%)", "precision_pct"),
             ("Recall (%)", "recall_pct"), ("Accuracy (%)", "accuracy_pct"))
            if payload["task_type"] == "classification"
            else (("R²", "r2_score"), ("MAE", "mae"), ("RMSE", "rmse"))
        )
        summary = {title: metrics[key] for title, key in fields if metrics.get(key) is not None}
        if summary:
            controls.append(metric_grid(summary))
        else:
            controls.append(supporting("Prediction metrics are unavailable for this run."))
    elif tab in {"EDA", "Score"} and isinstance(payload, dict):
        metrics = {key: value for key, value in payload.items()
                   if not isinstance(value, (dict, list, tuple))}
        nested = {key: value for key, value in payload.items() if key not in metrics and key != "charts"}
        charts = payload.get("charts") or []
        if metrics:
            controls.append(metric_grid(metrics))
        if charts:
            controls.append(heading("EDA charts", 18))
            controls.extend(
                ft.ExpansionTile(
                    title=ft.Text(chart["title"]),
                    expanded=index == 0,
                    controls=[chart_view(chart["png"], chart["title"])],
                )
                for index, chart in enumerate(charts)
            )
        if nested:
            controls.append(details(nested))
    else:
        controls.append(details(payload))
    return panel(ft.Column(controls, spacing=12))
