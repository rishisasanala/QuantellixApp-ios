"""Native Flet controls for the Sriya.AI analysis workspace."""
from base64 import b64decode
import math
import re

import flet as ft

INK = ft.Colors.ON_SURFACE
MUTED = ft.Colors.ON_SURFACE_VARIANT
TEAL = ft.Colors.ON_TERTIARY_CONTAINER
SURFACE = ft.Colors.SURFACE
BACKGROUND = ft.Colors.SURFACE_CONTAINER_LOW
LINE = ft.Colors.OUTLINE_VARIANT
PRIMARY = ft.Colors.PRIMARY
ACCENT_SURFACE = ft.Colors.PRIMARY_CONTAINER
ACCENT_INK = ft.Colors.ON_PRIMARY_CONTAINER
BRAND_BUTTON = ft.ButtonStyle(
    bgcolor={ft.ControlState.DISABLED: ft.Colors.SURFACE_CONTAINER_HIGHEST,
             ft.ControlState.DEFAULT: "#2563EB"},
    color={ft.ControlState.DISABLED: MUTED, ft.ControlState.DEFAULT: "#FFFFFF"},
)

TAB_DESCRIPTIONS = {
    "EDA": "Dataset shape, column types and missing values.",
    "Score": "Model performance and available SXI scores.",
    "Correlation Chart": "Relationships between the inputs and the selected outcome.",
    "Decision Tree": "Target Decision Tree - Business Interpretation",
    "Predictions": "Model Performance Metrics",
    "Improve": "Recommended actions and supporting model drivers.",
    "Agentic Summary": "Anomaly findings, drivers, downstream impact and QA.",
}


def panel(content, **kwargs):
    return ft.Container(
        content=content, bgcolor=SURFACE, border=ft.Border.all(1, LINE),
        border_radius=18, padding=16, **kwargs,
    )


def title_case(text):
    return re.sub(r"(?<!\w)[a-z]", lambda match: match.group().upper(), str(text))


def heading(text, size=22):
    return ft.Text(title_case(text), size=size, color=INK, weight=ft.FontWeight.BOLD)


def supporting(text):
    return ft.Text(text, color=MUTED, size=13)


def workflow_card(name, description, icon, accent, on_click):
    return panel(ft.Column([
        ft.Container(
            content=ft.Icon(icon, color=ACCENT_INK, size=24),
            bgcolor=accent, border_radius=12, padding=10,
        ),
        heading(name),
        supporting(description),
        ft.Button(name, icon=ft.Icons.ARROW_FORWARD_ROUNDED, data=name, on_click=on_click,
                  style=BRAND_BUTTON),
    ], spacing=10), col={"xs": 12, "md": 6})


def label(key):
    if str(key).startswith(("Current ", "Target ")):
        return key
    return {
        "r2": "R²", "R² score": "R² score", "MAE": "MAE", "RMSE": "RMSE", "WMAPE": "WMAPE",
        "mae": "Mean absolute error", "rmse": "Root mean squared error",
        "current_sxi": "Current SXI", "target_sxi": "Target SXI", "baseline_kpi": "Baseline KPI",
        "qa": "QA checks",
    }.get(key, str(key).replace("_", " ").capitalize())


_STAT_NUMBER = r"[+\-−]?(?:\d+(?:\.\d+)?|\.\d+)(?:e[+\-−]?\d+)?"
_R_P = rf"r\s*=\s*{_STAT_NUMBER}\s*,\s*p\s*[=<≤]\s*{_STAT_NUMBER}"
_PEARSON_SUMMARY = re.compile(
    rf"Across [\d,]+ aligned rows, Pearson r\s*=\s*{_STAT_NUMBER},\s*"
    rf"Spearman rho\s*=\s*{_STAT_NUMBER},\s*p\s*[=<≤]\s*{_STAT_NUMBER}\.\s*",
    re.IGNORECASE,
)
_ANNOTATED_STATS = re.compile(
    rf"\s*\(\s*{_R_P}\s*\)|"
    rf"\bKruskal-Wallis p\s*[=<≤]\s*{_STAT_NUMBER}\s*,\s*|"
    rf"\s*\(\s*(?:r\s*=|p\s*[=<≤])\s*{_STAT_NUMBER}\s*\)|"
    rf"\b{_R_P}|(?:,\s*)?\b(?:r\s*=|p\s*[=<≤])\s*{_STAT_NUMBER}",
    re.IGNORECASE,
)


def scalar(value):
    if value is None:
        return "Unavailable"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        return f"{value:,.4g}" if math.isfinite(value) else "Unavailable"
    if isinstance(value, str):
        text = re.sub(r"<[^>]+>", " ", value)
        return _ANNOTATED_STATS.sub("", _PEARSON_SUMMARY.sub("", text)).strip()
    return str(value)


def metric_grid(values):
    return ft.ResponsiveRow(
        [
            panel(ft.Column([
                supporting(title_case(label(key))),
                ft.Text(title_case(scalar(value)), color=INK, size=15,
                        weight=ft.FontWeight.BOLD),
            ], spacing=4),
                  col={"xs": 6, "md": 4})
            for key, value in values.items()
        ],
        spacing=8, run_spacing=8,
    )


def details(value, section="Finding"):
    if isinstance(value, dict) and value:
        return ft.Column([
            ft.ExpansionTile(title=heading(label(key), 14), controls=[details(item, "Insight" if key == "deep_insights" else "Finding")])
            if isinstance(item, (dict, list, tuple))
            else ft.ListTile(title=heading(label(key), 14), subtitle=ft.Text(scalar(item), selectable=True))
            for key, item in value.items()
        ], spacing=0)
    if isinstance(value, (list, tuple)) and value:
        return ft.Column([
            ft.ExpansionTile(
                title=heading(
                    str(f"Insight {index}" if section == "Insight" else item.get("title") or item.get("name") or item.get("headline") or item.get("heading") or item.get("segment") or f"{section} {index}")
                    if isinstance(item, dict) else f"{section} {index}", 14
                ),
                controls=[details(item)],
            ) if isinstance(item, (dict, list, tuple)) else ft.Text(scalar(item), selectable=True)
            for index, item in enumerate(value, 1)
        ], spacing=6)
    return ft.Text("No values available." if isinstance(value, (dict, list, tuple)) else scalar(value),
                   color=MUTED, selectable=True)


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
                ft.TextButton("Fit chart", on_click=fit, style=BRAND_BUTTON),
                ft.TextButton("Done", on_click=lambda _: page.pop_dialog(), style=BRAND_BUTTON),
            ],
        ))

    return ft.Column([
        ft.Container(
            content=ft.Image(src=image_bytes, height=260, fit=ft.BoxFit.CONTAIN, semantics_label=title),
            on_click=open_chart,
        ),
        ft.TextButton("Open zoomable chart", icon=ft.Icons.OPEN_IN_FULL, on_click=open_chart, style=BRAND_BUTTON),
    ], spacing=4, horizontal_alignment=ft.CrossAxisAlignment.STRETCH)


def report_tile(title, controls, *, subtitle=None, size=14):
    """Use the same left edge for a section title and its expanded content."""
    return ft.ExpansionTile(
        title=heading(title, size),
        subtitle=subtitle,
        tile_padding=ft.Padding(left=0, right=0, top=3, bottom=3),
        controls_padding=ft.Padding(left=0, right=4, top=8, bottom=14),
        expanded_alignment=ft.Alignment.TOP_LEFT,
        controls=[
            ft.Column(controls, spacing=8, horizontal_alignment=ft.CrossAxisAlignment.STRETCH)
        ],
    )


def scenario_trade_offs(trade_offs, *, recommended=False):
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
        bgcolor=SURFACE, border=ft.Border.all(1, PRIMARY if recommended else LINE), border_radius=10, padding=12,
    )]


def agent_console(payload, solution_code=None):
    steps = (
        ("Deep Search", "Operational Anomaly Audit", ft.Icons.SEARCH),
        ("Interpret", "Root-Cause Decomposition", ft.Icons.INSIGHTS_OUTLINED),
        *([("Reason", "Cross-Department Causal Impact", ft.Icons.ACCOUNT_TREE_OUTLINED)]
          if solution_code != "C1" else []),
        ("Explore", "Prioritized Remediation Scenarios", ft.Icons.EXPLORE_OUTLINED),
    )
    hero = ft.Container(
        padding=18,
        border_radius=20,
        gradient=ft.LinearGradient(colors=["#12254A", "#254E99"]),
        content=ft.Row([
            ft.Icon(ft.Icons.AUTO_AWESOME, color="#CBDFFF"),
            ft.Text("Agent Action Console", size=22, color="#FFFFFF",
                    weight=ft.FontWeight.BOLD, expand=True),
        ]),
    )
    cards = []
    for index, (title, section, icon) in enumerate(steps, 1):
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
                    ft.Text(label, color=INK, size=14, weight=ft.FontWeight.BOLD),
                    ft.Text(scalar((findings or {}).get(name)) if (findings or {}).get(name) else
                            "No saved finding for this section.", color=MUTED, selectable=True),
                ], spacing=5)
                for name, label in audit_labels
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
        cards.append(panel(ft.Column([
            ft.Row([
                ft.Container(content=ft.Icon(icon, color=ACCENT_INK, size=20),
                             bgcolor=ACCENT_SURFACE, border_radius=12, padding=9),
                ft.Column([
                    supporting(f"Step {index} · {'Explain' if title == 'Explore' else title}"),
                    heading(section, 16),
                ], spacing=2, expand=True),
            ], vertical_alignment=ft.CrossAxisAlignment.START),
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


def result_view(tab, payload, *, solution_code=None):
    controls = [heading(tab)]
    description = TAB_DESCRIPTIONS[tab]
    controls.append(heading(description, 15) if tab in {"Decision Tree", "Predictions"}
                    else supporting(description))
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
                controls.extend(ft.Row([ft.Text(name, expand=True), ft.Text(f"{weight:g}%")])
                                for name, weight in payload["features"])
            for node in payload.get("descriptions", [])[:3]:
                controls.append(report_tile(
                    f"{node['name']} · {node['importance']}",
                    size=16,
                    controls=[
                        *([heading("Insight", 13),
                           ft.Text(scalar(node["insight"]), text_align=ft.TextAlign.LEFT, selectable=True),
                           ft.Container(height=8)] if node.get("insight") else []),
                        heading("Recommendation", 13),
                        ft.Text(scalar(node["recommendation"]), text_align=ft.TextAlign.LEFT, selectable=True),
                    ],
                ))
    elif tab == "Improve":
        recommendation = payload.get("recommended_action")
        controls = [ft.Row([
            ft.Icon(ft.Icons.BOLT_OUTLINED, color=PRIMARY),
            heading("Recommended Action", 18),
        ])]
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
                            ft.Text("•"),
                            ft.Text(selectable=True, expand=True, spans=[
                                ft.TextSpan(title_case(item.get("title", "Insight")) + ": ",
                                            style=ft.TextStyle(weight=ft.FontWeight.BOLD)),
                                ft.TextSpan(scalar(item.get("text"))),
                            ]),
                        ], vertical_alignment=ft.CrossAxisAlignment.START))
            for key, value in recommendation.items():
                if key != "insight":
                    paragraphs.append(ft.Column([
                        heading(label(key), 14),
                        ft.Text(scalar(value), text_align=ft.TextAlign.LEFT, selectable=True),
                    ], spacing=7, horizontal_alignment=ft.CrossAxisAlignment.STRETCH))
        else:
            paragraphs.append(supporting(scalar(recommendation)))
        controls.append(ft.Container(content=ft.Column(paragraphs, spacing=16, horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
                                     bgcolor=BACKGROUND, padding=14, border_radius=12,
                                     border=ft.Border.all(1, LINE)))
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
            controls.append(metric_grid(summary))
        else:
            controls.append(supporting("Prediction metrics are unavailable for this run."))
    elif tab in {"EDA", "Score"} and isinstance(payload, dict):
        if tab == "Score":
            controls = [heading("Model Performance Metrics")]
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
                        text = str(value).strip()
                        try:
                            float(text)
                        except ValueError:
                            pass
                        else:
                            value = f"{text}%" if code == "G1" else f"${text}"
                score[label_key] = value
            payload = score
        metrics = {key: value for key, value in payload.items()
                   if not isinstance(value, (dict, list, tuple))}
        nested = {key: value for key, value in payload.items()
                  if key not in metrics and key not in {"charts", "deep_insights"}}
        insights = payload.get("deep_insights") or []
        charts = payload.get("charts") or []
        if metrics:
            controls.append(metric_grid(metrics))
        if charts:
            controls.append(heading("EDA charts", 18))
            controls.extend(
                ft.ExpansionTile(
                    title=heading(chart["title"], 14),
                    controls=[chart_view(chart["png"], chart["title"])],
                )
                for chart in charts
            )
        if nested:
            controls.append(details(nested))
        if insights:
            controls.append(heading("Deep Insights", 18))
            controls.extend(
                report_tile(f"Insight {index} · {insight['badge']}" if insight.get("badge") else f"Insight {index}",
                            subtitle=supporting(scalar(insight["headline"])) if insight.get("headline") else None,
                            controls=[
                                *([ft.Text(scalar(insight["detail"]), selectable=True)] if insight.get("detail") else []),
                                *([heading("Why It Matters", 13), ft.Text(scalar(insight["impact"]), selectable=True)]
                                  if insight.get("impact") else []),
                            ])
                for index, insight in enumerate(insights, 1)
            )
    else:
        controls.append(details(payload))
    return panel(ft.Column(controls, spacing=12))
