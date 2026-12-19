"""iOS visual design for SriyaAi ("Aurora").

The data shown for each result tab is selected exactly as in presentation.py
(the Android design); only the visual design differs. It follows Apple's
Human Interface Guidelines: grouped backgrounds, inset cards, large titles,
SF-style type sizes and system colors.
"""
from base64 import b64decode

import flet as ft

from presentation import TAB_DESCRIPTIONS, label, scalar

# iOS system palette
BG = "#F2F2F7"          # systemGroupedBackground
CARD = "#FFFFFF"
INK = "#1C1C1E"         # label
SECONDARY = "#6E6E73"   # secondaryLabel
TERTIARY = "#AEAEB2"
SEPARATOR = "#E5E5EA"
FILL = "#EEEEF3"        # tertiarySystemFill
ACCENT = "#5856D6"      # systemIndigo
ACCENT_2 = "#AF52DE"    # systemPurple
ACCENT_SOFT = "#ECEBFB"
GREEN = "#34C759"
ORANGE = "#FF9500"
TEAL = "#30B0C7"
BLUE = "#007AFF"
PINK = "#FF2D55"
MINT = "#00C7BE"

GRADIENT = ft.LinearGradient(
    begin=ft.Alignment.TOP_LEFT, end=ft.Alignment.BOTTOM_RIGHT, colors=[ACCENT, ACCENT_2],
)
SHADOW = ft.BoxShadow(blur_radius=24, spread_radius=-14, color="#33000000", offset=ft.Offset(0, 10))

TAB_STYLE = {
    "EDA": (ft.Icons.TABLE_VIEW_ROUNDED, BLUE),
    "Score": (ft.Icons.SPEED_ROUNDED, ORANGE),
    "Correlate": (ft.Icons.HUB_OUTLINED, TEAL),
    "Decision Tree": (ft.Icons.ACCOUNT_TREE_OUTLINED, GREEN),
    "Predictions": (ft.Icons.TRENDING_UP_ROUNDED, PINK),
    "Improve": (ft.Icons.AUTO_FIX_HIGH_ROUNDED, MINT),
    "Agentic": (ft.Icons.AUTO_AWESOME, ACCENT),
}


def text(value, size=15, color=INK, weight=None, selectable=False, **kwargs):
    return ft.Text(value, size=size, color=color, weight=weight, selectable=selectable, **kwargs)


def headline(value, size=17):
    return text(value, size=size, weight=ft.FontWeight.W_600)


def footnote(value, color=SECONDARY, size=13):
    return text(value, size=size, color=color)


def section_header(value):
    """Small uppercase caption above an inset group, as in iOS Settings."""
    return ft.Container(
        padding=ft.Padding.only(left=16, bottom=2, top=6),
        content=ft.Text(value.upper(), size=12, color=SECONDARY, weight=ft.FontWeight.W_500,
                        style=ft.TextStyle(letter_spacing=0.6)),
    )


def card(content, padding=16, **kwargs):
    return ft.Container(content=content, bgcolor=CARD, border_radius=20, padding=padding,
                        shadow=SHADOW, **kwargs)


def icon_tile(icon, color, size=32):
    """Rounded-square colored icon, like the icons in iOS Settings."""
    return ft.Container(
        width=size, height=size, border_radius=size * 0.28, bgcolor=color,
        alignment=ft.Alignment.CENTER,
        content=ft.Icon(icon, color="#FFFFFF", size=size * 0.56),
    )


def pill(value, icon=None, color=ACCENT, bgcolor=ACCENT_SOFT):
    items = [ft.Icon(icon, size=14, color=color)] if icon else []
    items.append(text(value, size=12, color=color, weight=ft.FontWeight.W_600))
    return ft.Container(
        padding=ft.Padding.symmetric(horizontal=10, vertical=5), border_radius=999, bgcolor=bgcolor,
        content=ft.Row(items, spacing=4, tight=True),
    )


def metric_grid(values, color=ACCENT):
    return ft.ResponsiveRow(
        [
            card(ft.Column([
                ft.Container(width=18, height=3, border_radius=2, bgcolor=color),
                footnote(label(key), size=12),
                text(scalar(value), size=22, weight=ft.FontWeight.BOLD, selectable=True),
            ], spacing=6), padding=14, col={"xs": 6, "md": 4})
            for key, value in values.items()
        ],
        spacing=10, run_spacing=10,
    )


def details(value):
    if isinstance(value, dict) and value:
        return ft.Column([
            ft.ExpansionTile(
                title=text(label(key), size=15, weight=ft.FontWeight.W_500),
                controls=[details(item)], shape=ft.RoundedRectangleBorder(radius=12),
                collapsed_shape=ft.RoundedRectangleBorder(radius=12), icon_color=ACCENT,
            )
            if isinstance(item, (dict, list, tuple))
            else ft.ListTile(
                dense=True,
                title=footnote(label(key), size=12),
                subtitle=text(scalar(item), size=15, selectable=True),
            )
            for key, item in value.items()
        ], spacing=0)
    if isinstance(value, (list, tuple)) and value:
        return ft.Column([
            ft.ExpansionTile(
                title=text(
                    str(item.get("title") or item.get("name") or f"Item {index}")
                    if isinstance(item, dict) else f"Item {index}",
                    size=15, weight=ft.FontWeight.W_500,
                ),
                controls=[details(item)], shape=ft.RoundedRectangleBorder(radius=12),
                collapsed_shape=ft.RoundedRectangleBorder(radius=12), icon_color=ACCENT,
            ) if isinstance(item, (dict, list, tuple)) else text(scalar(item), selectable=True)
            for index, item in enumerate(value, 1)
        ], spacing=6)
    return text("No values available." if isinstance(value, (dict, list, tuple)) else scalar(value),
                color=SECONDARY, selectable=True)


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
            title=headline(title),
            inset_padding=ft.Padding.all(8),
            content_padding=ft.Padding.all(12),
            content=ft.Container(
                width=max(180, (page.width or 360) - 48),
                height=max(150, (page.height or 640) - 210),
                content=ft.Column([
                    footnote("Pinch to zoom · Drag to move"),
                    viewer,
                ]),
            ),
            actions=[
                ft.IconButton(ft.Icons.REMOVE, tooltip="Zoom out", on_click=zoom_out),
                ft.IconButton(ft.Icons.ADD, tooltip="Zoom in", on_click=zoom_in),
                ft.TextButton("Fit", on_click=fit),
                ft.TextButton("Done", on_click=lambda _: page.pop_dialog()),
            ],
        ))

    return ft.Container(
        on_click=open_chart, border_radius=16, bgcolor="#FAFAFC",
        clip_behavior=ft.ClipBehavior.ANTI_ALIAS, border=ft.Border.all(1, SEPARATOR),
        content=ft.Stack([
            ft.Container(
                padding=8,
                content=ft.Image(src=image_bytes, height=230, fit=ft.BoxFit.CONTAIN, semantics_label=title),
            ),
            ft.Container(
                right=10, bottom=10,
                content=pill("Tap to zoom", ft.Icons.ZOOM_OUT_MAP_ROUNDED, color="#FFFFFF", bgcolor="#991C1C1E"),
            ),
        ]),
    )


def feature_bars(features, color):
    rows = []
    for name, weight in features:
        share = weight / 100 if isinstance(weight, (int, float)) else 0
        rows.append(ft.Column([
            ft.Row([text(name, size=14, expand=True), text(f"{weight:g}%", size=14, color=SECONDARY)]),
            ft.ProgressBar(value=min(max(share, 0), 1), color=color, bgcolor=FILL,
                           bar_height=6, border_radius=3),
        ], spacing=6))
    return card(ft.Column(rows, spacing=14))


def labelled(icon, color, caption, body):
    return ft.Column([
        ft.Row([ft.Icon(icon, size=15, color=color), footnote(caption, color=color, size=12)], spacing=6),
        text(scalar(body), selectable=True),
    ], spacing=4)


def result_view(tab, payload):
    icon, color = TAB_STYLE[tab]
    controls = [ft.Row([
        icon_tile(icon, color, 40),
        ft.Column([headline(tab, 20), footnote(TAB_DESCRIPTIONS[tab])], spacing=2, expand=True),
    ], spacing=12)]
    if tab == "Agentic" and isinstance(payload, dict):
        controls.append(ft.Row([pill(f"Provider · {payload['analysis_source']}", ft.Icons.BOLT_ROUNDED)],
                               wrap=True))
        for title, body in payload.get("executive_findings", {}).items():
            controls.append(card(ft.Column([
                ft.Container(width=24, height=4, border_radius=2, gradient=GRADIENT),
                headline(title, 16),
                text(scalar(body), selectable=True),
            ], spacing=8)))
        controls.append(card(details({key: value for key, value in payload.items()
                                      if key not in {"analysis_source", "executive_findings"}}), padding=6))
    elif tab in {"Correlate", "Decision Tree"}:
        if payload.get("png"):
            controls.append(chart_view(payload["png"], tab))
        else:
            controls.append(footnote("This run did not produce a chart for this view."))
        if tab == "Decision Tree":
            if payload.get("features"):
                controls.append(section_header("Top 5 features"))
                controls.append(feature_bars(payload["features"], color))
            for node in payload.get("descriptions", []):
                controls.append(card(ft.Column([
                    ft.Row([headline(node["name"], 16), pill(str(node["importance"]), color=color,
                                                             bgcolor="#1A34C759")],
                           alignment=ft.MainAxisAlignment.SPACE_BETWEEN, wrap=True),
                    labelled(ft.Icons.LIGHTBULB_OUTLINE_ROUNDED, ORANGE, "Business insight", node["insight"]),
                    labelled(ft.Icons.FLAG_OUTLINED, ACCENT, "Recommendation", node["recommendation"]),
                ], spacing=10)))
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
            controls.append(metric_grid(summary, color))
        else:
            controls.append(footnote("Prediction metrics are unavailable for this run."))
    elif tab in {"EDA", "Score"} and isinstance(payload, dict):
        metrics = {key: value for key, value in payload.items()
                   if not isinstance(value, (dict, list, tuple))}
        nested = {key: value for key, value in payload.items() if key not in metrics and key != "charts"}
        charts = payload.get("charts") or []
        if metrics:
            controls.append(metric_grid(metrics, color))
        if charts:
            controls.append(section_header("EDA charts"))
            controls.append(card(ft.Column([
                ft.ExpansionTile(
                    title=text(chart["title"], size=15, weight=ft.FontWeight.W_500),
                    expanded=index == 0, icon_color=ACCENT,
                    shape=ft.RoundedRectangleBorder(radius=12),
                    collapsed_shape=ft.RoundedRectangleBorder(radius=12),
                    controls=[ft.Container(padding=ft.Padding.only(bottom=8),
                                           content=chart_view(chart["png"], chart["title"]))],
                )
                for index, chart in enumerate(charts)
            ], spacing=0), padding=6))
        if nested:
            controls.append(card(details(nested), padding=6))
    else:
        controls.append(card(details(payload), padding=6))
    return ft.Container(content=ft.Column(controls, spacing=14))
