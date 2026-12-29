"""iOS visual design for SriyaAI ("Aurora").

Every result tab selects and words its data exactly as presentation.py (the
Android design) does: the same values, headings and text, through the shared
label(), scalar(), title_case() and TAB_DESCRIPTIONS. Only the visual design
differs. It follows Apple's Human Interface Guidelines: grouped backgrounds,
inset cards, large titles, SF-style type sizes and system colors.
"""
from base64 import b64decode
import math
import re

import flet as ft

from presentation import TAB_DESCRIPTIONS, label, scalar, title_case

# iOS system palette
BG = "#F2F2F7"          # systemGroupedBackground
CARD = "#FFFFFF"
INK = "#1C1C1E"         # label
SECONDARY = "#6E6E73"   # secondaryLabel
SEPARATOR = "#E5E5EA"
FILL = "#EEEEF3"        # tertiarySystemFill
ACCENT = "#5856D6"      # systemIndigo
ACCENT_2 = "#AF52DE"    # systemPurple
ACCENT_SOFT = "#ECEBFB"
GREEN = "#34C759"
GREEN_TEXT = "#248A3D"
ORANGE = "#FF9500"
TEAL_TINT = "#30B0C7"
BLUE = "#007AFF"
PINK = "#FF2D55"
MINT = "#00C7BE"

# The names main.py uses, mapped to the iOS palette, so main_ios.py can keep
# Android's workflow code line for line.
MUTED = SECONDARY
TEAL = GREEN_TEXT
SURFACE = CARD
BACKGROUND = BG
LINE = SEPARATOR
PRIMARY = ACCENT
ACCENT_SURFACE = ACCENT_SOFT
ACCENT_INK = ACCENT
BRAND_BUTTON = ft.ButtonStyle(color=ACCENT)

GRADIENT = ft.LinearGradient(
    begin=ft.Alignment.TOP_LEFT, end=ft.Alignment.BOTTOM_RIGHT, colors=[ACCENT, ACCENT_2],
)
SHADOW = ft.BoxShadow(blur_radius=24, spread_radius=-14, color="#33000000", offset=ft.Offset(0, 10))

TAB_STYLE = {
    "EDA": (ft.Icons.TABLE_VIEW_ROUNDED, BLUE),
    "Score": (ft.Icons.SPEED_ROUNDED, ORANGE),
    "Correlation Chart": (ft.Icons.HUB_OUTLINED, TEAL_TINT),
    "Decision Tree": (ft.Icons.ACCOUNT_TREE_OUTLINED, GREEN),
    "Predictions": (ft.Icons.TRENDING_UP_ROUNDED, PINK),
    "Improve": (ft.Icons.AUTO_FIX_HIGH_ROUNDED, MINT),
    "Agentic Summary": (ft.Icons.AUTO_AWESOME, ACCENT),
}


# ---------------------------------------------------------------- primitives
def text(value, size=15, color=INK, weight=None, selectable=False, **kwargs):
    return ft.Text(value, size=size, color=color, weight=weight, selectable=selectable, **kwargs)


def headline(value, size=17):
    return text(value, size=size, weight=ft.FontWeight.W_600)


def footnote(value, color=SECONDARY, size=13):
    return text(value, size=size, color=color)


def heading(value, size=22):
    """Same wording as Android's heading(): Title Case."""
    return ft.Text(title_case(value), size=size, color=INK, weight=ft.FontWeight.BOLD)


def supporting(value):
    return ft.Text(value, color=SECONDARY, size=14)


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


def panel(content, **kwargs):
    return card(content, **kwargs)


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


def _tile_shape(tile):
    tile.shape = tile.collapsed_shape = ft.RoundedRectangleBorder(radius=12)
    tile.icon_color = tile.collapsed_icon_color = ACCENT
    return tile


# ------------------------------------------------- same structure as Android
def metric_grid(values, color=ACCENT):
    return ft.ResponsiveRow(
        [
            card(ft.Column([
                ft.Container(width=18, height=3, border_radius=2, bgcolor=color),
                text(title_case(label(key)), size=12, color=SECONDARY),
                # As on Android: the whole value in Title Case ("0.73 Days") at 15 pt, and
                # no fixed tile height, so a long value wraps and the tile grows to fit.
                text(title_case(scalar(value)), size=15, weight=ft.FontWeight.BOLD),
            ], spacing=6), padding=14, col={"xs": 6, "md": 4})
            for key, value in values.items()
        ],
        spacing=10, run_spacing=10,
    )


def details(value, section="Finding"):
    if isinstance(value, dict) and value:
        return ft.Column([
            _tile_shape(ft.ExpansionTile(
                title=heading(label(key), 14),
                controls=[details(item, "Insight" if key == "deep_insights" else "Finding")],
            ))
            if isinstance(item, (dict, list, tuple))
            else ft.ListTile(dense=True, title=heading(label(key), 14),
                             subtitle=text(scalar(item), size=15, color=SECONDARY, selectable=True))
            for key, item in value.items()
        ], spacing=0)
    if isinstance(value, (list, tuple)) and value:
        return ft.Column([
            _tile_shape(ft.ExpansionTile(
                title=heading(
                    str(f"Insight {index}" if section == "Insight" else item.get("title") or item.get("name") or item.get("headline") or item.get("heading") or item.get("segment") or f"{section} {index}")
                    if isinstance(item, dict) else f"{section} {index}", 14
                ),
                controls=[details(item)],
            )) if isinstance(item, (dict, list, tuple)) else text(scalar(item), selectable=True)
            for index, item in enumerate(value, 1)
        ], spacing=6)
    return text("No values available." if isinstance(value, (dict, list, tuple)) else scalar(value),
                color=SECONDARY, selectable=True)


def chart_view(png, title):
    title = title_case(title)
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
                    supporting("Pinch with two fingers to zoom. Drag to move the chart."),
                    viewer,
                ]),
            ),
            actions=[
                ft.IconButton(ft.Icons.REMOVE, tooltip="Zoom out", on_click=zoom_out),
                ft.IconButton(ft.Icons.ADD, tooltip="Zoom in", on_click=zoom_in),
                ft.TextButton("Fit chart", on_click=fit, style=BRAND_BUTTON),
                ft.TextButton("Done", on_click=lambda _: page.pop_dialog(), style=BRAND_BUTTON),
            ],
        ))

    return ft.Column([
        ft.Container(
            on_click=open_chart, border_radius=16, bgcolor="#FAFAFC",
            clip_behavior=ft.ClipBehavior.ANTI_ALIAS, border=ft.Border.all(1, SEPARATOR), padding=8,
            content=ft.Image(src=image_bytes, height=260, fit=ft.BoxFit.CONTAIN, semantics_label=title),
        ),
        ft.TextButton("Open zoomable chart", icon=ft.Icons.OPEN_IN_FULL, on_click=open_chart,
                      style=BRAND_BUTTON),
    ], spacing=4, horizontal_alignment=ft.CrossAxisAlignment.STRETCH)


def report_tile(title, controls, *, subtitle=None, size=14):
    """A collapsible section: a title with its content underneath."""
    return _tile_shape(ft.ExpansionTile(
        title=heading(title, size),
        subtitle=subtitle,
        tile_padding=ft.Padding(left=4, right=4, top=3, bottom=3),
        controls_padding=ft.Padding(left=4, right=4, top=8, bottom=14),
        expanded_alignment=ft.Alignment.TOP_LEFT,
        controls=[
            ft.Column(controls, spacing=8, horizontal_alignment=ft.CrossAxisAlignment.STRETCH)
        ],
    ))


def feature_rows(features, color):
    # As on Android: each driver's name and its share, with no bars (a bar for a
    # 7% driver looks almost empty and reads as a weak result).
    rows = [
        ft.Row([text(name, size=14, expand=True), text(f"{weight:g}%", size=14, weight=ft.FontWeight.W_600)])
        for name, weight in features
    ]
    return card(ft.Column(rows, spacing=12))


def scenario_trade_offs(trade_offs, *, recommended=False):
    # Same rows, labels, values and colour rules as Android; iOS rounded box.
    if not trade_offs:
        return []
    title = heading("Trade-Off Evaluation", 13)
    rows = [
        ft.Row([
            ft.Text(label, color=MUTED, size=13, expand=2),
            ft.Text(scalar(value), size=13, weight=ft.FontWeight.BOLD,
                    color=(TEAL if recommended or label == "AI Feasibility" else PRIMARY)
                    if label in {"Projected Recovery", "AI Feasibility"} else INK,
                    text_align=ft.TextAlign.RIGHT, selectable=True, expand=3),
        ], vertical_alignment=ft.CrossAxisAlignment.START)
        for label, value in trade_offs.items()
    ]
    return [ft.Container(
        content=ft.Column([
            ft.Row([ft.Icon(ft.Icons.BALANCE, size=16, color=PRIMARY), title], spacing=6),
            *rows,
        ], spacing=8),
        bgcolor=FILL, border=ft.Border.all(1, PRIMARY if recommended else LINE), border_radius=12, padding=12,
    )]


def agent_console(payload, solution_code=None):
    steps = (
        ("Deep Search", "Operational Anomaly Audit", ft.Icons.SEARCH, BLUE),
        ("Interpret", "Root-Cause Decomposition", ft.Icons.INSIGHTS_OUTLINED, ORANGE),
        *([("Reason", "Cross-Department Causal Impact", ft.Icons.ACCOUNT_TREE_OUTLINED, GREEN)]
          if solution_code != "C1" else []),
        ("Explore", "Prioritized Remediation Scenarios", ft.Icons.EXPLORE_OUTLINED, PINK),
    )
    hero = ft.Container(
        padding=20, border_radius=24, gradient=GRADIENT, shadow=SHADOW,
        content=ft.Row([
            ft.Container(width=40, height=40, border_radius=12, bgcolor="#33FFFFFF",
                         alignment=ft.Alignment.CENTER,
                         content=ft.Icon(ft.Icons.AUTO_AWESOME, color="#FFFFFF", size=22)),
            ft.Text("Agent Action Console", size=22, color="#FFFFFF",
                    weight=ft.FontWeight.BOLD, expand=True),
        ], spacing=12),
    )
    cards = []
    for index, (title, section, icon, color) in enumerate(steps, 1):
        findings = payload.get(title)
        if title == "Deep Search":
            scope = f" in Solution {solution_code}" if solution_code else ""
            audit_labels = (
                ("What", f"WHAT (Operational Findings{scope})"),
                ("When", "WHEN (Operational Timeline)"),
                ("Where", "WHERE (Observed Segment Localization)"),
            )
            body = [
                ft.Column([
                    ft.Text(caption, color=INK, size=14, weight=ft.FontWeight.BOLD),
                    ft.Text(scalar((findings or {}).get(name)) if (findings or {}).get(name) else
                            "No saved finding for this section.", color=SECONDARY, selectable=True),
                ], spacing=5)
                for name, caption in audit_labels
            ]
        elif title == "Interpret":
            body = [
                report_tile(
                    rank,
                    subtitle=supporting(driver.get("name") or "Driver"),
                    controls=[
                        heading("Detailed Finding", 13),
                        ft.Text(scalar(driver.get("Detailed Finding")), selectable=True),
                        *([ft.Container(height=6), heading("Remediation Pivot", 13),
                           ft.Text(scalar(driver["Remediation Pivot"]), text_align=ft.TextAlign.LEFT,
                                   selectable=True)] if driver.get("Remediation Pivot") else []),
                    ],
                )
                for rank, driver in (findings or {}).items()
            ]
        elif title == "Reason":
            body = [
                report_tile(
                    name,
                    controls=[
                        report_tile(item["title"], size=13, controls=[
                            ft.Text(scalar(item["text"]), text_align=ft.TextAlign.LEFT, selectable=True)
                        ])
                        for item in entries
                    ],
                )
                for name, entries in (findings or {}).items() if entries
            ]
        else:
            body = [
                report_tile(f"{name} (Recommended)" if scenario.get("Recommended") else name,
                            subtitle=supporting(scalar(scenario.get("Title"))), controls=[
                    *([supporting(scalar(scenario["Horizon"]))] if scenario.get("Horizon") else []),
                    *([heading("Owner", 13), ft.Text(scalar(scenario["Owner"]), selectable=True)]
                      if scenario.get("Owner") else []),
                    *[ft.Text(f"• {scalar(step)}", selectable=True) for step in (scenario.get("Steps") or [])],
                    *scenario_trade_offs(scenario.get("Trade-Off Evaluation") or {},
                                         recommended=bool(scenario.get("Recommended"))),
                ])
                for name, scenario in sorted((findings or {}).items())
            ]
        cards.append(card(ft.Column([
            ft.Row([
                icon_tile(icon, color, 38),
                ft.Column([
                    footnote(f"Step {index} · {'Explain' if title == 'Explore' else title}", size=12),
                    heading(section, 16),
                ], spacing=2, expand=True),
            ], spacing=12, vertical_alignment=ft.CrossAxisAlignment.START),
            *([supporting("Get three prioritized action plans (L1 - L3) to fix the issue, each showing the owner, concrete steps, and trade-offs in recovery, effort, and timeline.")]
              if title == "Explore" else []),
            *(body or [supporting("The dataset did not provide enough evidence for this section.")]),
        ], spacing=12, horizontal_alignment=ft.CrossAxisAlignment.STRETCH)))
    return ft.Column([
        hero,
        supporting(
            "Autonomously uncovering operational bottlenecks, net revenue at risk, and validated recovery playbooks"
            if solution_code == "C1" else
            "Autonomous cross-department investigation uncovering operational bottlenecks, net revenue at risk, and validated recovery playbooks."
        ),
        *cards,
    ], spacing=12)


def _header(tab, title=None, description=None, emphasize=False):
    icon, color = TAB_STYLE[tab]
    column = [heading(title or tab, 20)]
    if description:
        column.append(heading(description, 15) if emphasize else supporting(description))
    return ft.Row([icon_tile(icon, color, 40), ft.Column(column, spacing=2, expand=True)], spacing=12)


def result_view(tab, payload, *, solution_code=None):
    _, color = TAB_STYLE[tab]
    description = TAB_DESCRIPTIONS[tab]
    controls = [_header(tab, description=description, emphasize=tab in {"Decision Tree", "Predictions"})]
    if tab == "Agentic Summary" and isinstance(payload, dict):
        return ft.Container(content=agent_console(payload, solution_code))
    elif tab in {"Correlation Chart", "Decision Tree"}:
        if payload.get("png"):
            if tab == "Correlation Chart":
                controls = []
            controls.append(chart_view(payload["png"], tab))
        else:
            controls.append(supporting("This run did not produce a chart for this view."))
        if tab == "Decision Tree":
            if payload.get("note"):
                controls.append(supporting(payload["note"]))
            if payload.get("features"):
                controls.append(heading("Feature Importance - Top 5 Drivers", 18))
                controls.append(feature_rows(payload["features"], color))
            for node in payload.get("descriptions", [])[:3]:
                controls.append(card(report_tile(
                    f"{node['name']} · {node['importance']}",
                    size=16,
                    controls=[
                        *([heading("Insight", 13),
                           ft.Text(scalar(node["insight"]), text_align=ft.TextAlign.LEFT, selectable=True),
                           ft.Container(height=8)] if node.get("insight") else []),
                        heading("Recommendation", 13),
                        ft.Text(scalar(node["recommendation"]), text_align=ft.TextAlign.LEFT, selectable=True),
                    ],
                ), padding=8))
    elif tab == "Improve":
        recommendation = payload.get("recommended_action")
        controls = [ft.Row([
            icon_tile(ft.Icons.BOLT_OUTLINED, color, 40),
            heading("Recommended Action", 18),
        ], spacing=12)]
        if payload.get("generation_source") == "openai":
            controls.append(supporting("Recommended Action is generated by the LLM (OpenAI)."))
        elif recommendation:
            controls.append(supporting("Recommended action is based on the available analysis."))
        paragraphs = []
        if isinstance(recommendation, dict):
            insights = recommendation.get("insight") or []
            if insights:
                paragraphs.append(heading("Insight", 15))
                for item in insights:
                    if isinstance(item, dict):
                        paragraphs.append(ft.Row([
                            ft.Text("•", color=color, weight=ft.FontWeight.BOLD),
                            ft.Text(selectable=True, expand=True, color=INK, spans=[
                                ft.TextSpan(title_case(item.get("title", "Insight")) + ": ",
                                            style=ft.TextStyle(weight=ft.FontWeight.BOLD)),
                                ft.TextSpan(scalar(item.get("text"))),
                            ]),
                        ], spacing=10, vertical_alignment=ft.CrossAxisAlignment.START))
            for key, value in recommendation.items():
                if key != "insight":
                    paragraphs.append(ft.Column([
                        heading(label(key), 14),
                        ft.Text(scalar(value), color=INK, text_align=ft.TextAlign.LEFT, selectable=True),
                    ], spacing=7, horizontal_alignment=ft.CrossAxisAlignment.STRETCH))
        else:
            paragraphs.append(supporting(scalar(recommendation)))
        controls.append(card(ft.Column(paragraphs, spacing=16,
                                       horizontal_alignment=ft.CrossAxisAlignment.STRETCH)))
    elif tab == "Predictions":
        metrics = payload["metrics"]
        fields = (
            (("F1 score", "f1_score"), ("Precision (%)", "precision_pct"),
             ("Recall (%)", "recall_pct"), ("Accuracy (%)", "accuracy_pct"))
            if payload["task_type"] == "classification"
            else (("R² score", "r2_score"), ("MAE", "mae"), ("RMSE", "rmse"), ("WMAPE", "wmape"))
        )
        formatted_errors = payload.get("formatted_errors", {})
        summary = {title: formatted_errors.get(title, metrics[key])
                   for title, key in fields if metrics.get(key) is not None}
        if "R² score" in summary:
            score = float(summary["R² score"])
            summary["R² score"] = f"{score:.2f}" if math.isfinite(score) else None
        if summary:
            controls.append(metric_grid(summary, color))
        else:
            controls.append(supporting("Prediction metrics are unavailable for this run."))
    elif tab in {"EDA", "Score"} and isinstance(payload, dict):
        if tab == "Score":
            controls = [_header(tab, title="Model Performance Metrics")]
            # As on Android: G1/G2 show Current/Target DXI, the target's labels use its
            # short column name, and G1/G2 target values get "%" (G1) or "$" (G2).
            code = (solution_code or "").upper()
            target_name = payload.get("target")
            score = {}
            for key, value in payload.items():
                label_key = key
                if code in {"G1", "G2"}:
                    label_key = {"current_sxi": "Current DXI", "target_sxi": "Target DXI"}.get(key, key)
                if target_name and key in (f"Current {target_name}", f"Target {target_name}"):
                    # Desktop results can include both a description and the column name.
                    column = re.search(r"\s+\(([\w]+)\)$", str(target_name))
                    variable = column[1] if column else str(target_name)
                    prefix = key.split(" ", 1)[0]
                    label_key = f"{prefix} {variable.replace('_', ' ')}"
                    if code in {"G1", "G2"} and value is not None:
                        text_value = str(value).strip()
                        try:
                            float(text_value)
                        except ValueError:
                            pass
                        else:
                            value = f"{text_value}%" if code == "G1" else f"${text_value}"
                score[label_key] = value
            payload = score
        metrics = {key: value for key, value in payload.items()
                   if not isinstance(value, (dict, list, tuple))}
        nested = {key: value for key, value in payload.items()
                  if key not in metrics and key not in {"charts", "deep_insights"}}
        insights = payload.get("deep_insights") or []
        charts = payload.get("charts") or []
        if metrics:
            controls.append(metric_grid(metrics, color))
        if charts:
            controls.append(heading("EDA charts", 18))
            controls.append(card(ft.Column([
                _tile_shape(ft.ExpansionTile(
                    title=heading(chart["title"], 14),
                    controls=[ft.Container(padding=ft.Padding.only(bottom=8),
                                           content=chart_view(chart["png"], chart["title"]))],
                ))
                for chart in charts
            ], spacing=0), padding=6))
        if nested:
            controls.append(card(details(nested), padding=6))
        if insights:
            controls.append(heading("Deep Insights", 18))
            controls.extend(
                card(report_tile(
                    f"Insight {index} · {insight['badge']}" if insight.get("badge") else f"Insight {index}",
                    subtitle=supporting(scalar(insight["headline"])) if insight.get("headline") else None,
                    controls=[
                        *([ft.Text(scalar(insight["detail"]), selectable=True)] if insight.get("detail") else []),
                        *([heading("Why It Matters", 13), ft.Text(scalar(insight["impact"]), selectable=True)]
                          if insight.get("impact") else []),
                    ],
                ), padding=8)
                for index, insight in enumerate(insights, 1)
            )
    else:
        controls.append(card(details(payload), padding=6))
    return ft.Container(content=ft.Column(controls, spacing=14))
