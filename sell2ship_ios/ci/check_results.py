"""Check what Sell 2 Ship did in the iOS Simulator (CI).

usage: python check_results.py <layout.jsonl from mock_portal.py> <app log> [screens.txt]

Fails (exit 1) unless:
  * with no server, the app showed its connection screen;
  * it connected to the server and fitted every page to the iPhone: laid out
    at the phone's width, not zoomed out, nothing past the right edge, no
    text under 11 px;
  * a page's alert() was shown (the iOS web view shows none by itself);
  * a server download, a file made in the page and the EDA report's
    "Download as PDF" (window.print) all reached the iOS share sheet;
  * a dataset the app streamed into the page (as after a pick in the iOS file
    picker) arrived whole in the page's file input;
  * the screenshots show what they should (screens.txt, from screen_check.py):
    the app's own connection screen, not a blank page, and the share sheet
    on screen for each download.
The pages are made-up TEST PAGES (mock_portal.py), not the Sell-2-Ship portal.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PAGES = ("portal", "eda", "dashboard")
FILES = ("master_dataset.csv", "segment_customers.csv", "sriya.ai_EDA_Report_demo.pdf")


def main(layout_path: str, log_path: str, screens_path: str = "") -> int:
    problems: list[str] = []
    layout = Path(layout_path)
    reports = []
    if layout.exists():
        reports = [json.loads(line) for line in layout.read_text(encoding="utf-8").splitlines() if line.strip()]
    log_file = Path(log_path)
    log = log_file.read_text(encoding="utf-8") if log_file.exists() else ""

    print("Pages as the app showed them:")
    for r in reports:
        print(
            f"  {r.get('page')!s:16} width {r.get('vw')} (page {r.get('scrollWidth')}) scale {r.get('scale')} "
            f"viewport {r.get('viewport')} iOS script {r.get('bridge')} small text {r.get('smallText')}/{r.get('texts')} "
            f"past the edge {r.get('overflowing')}"
        )
    for name in PAGES:
        seen = [r for r in reports if r.get("page") == name]
        if not seen:
            problems.append(f"The {name} page did not report its layout (was it opened?).")
            continue
        r = seen[0]
        if not r.get("bridge"):
            problems.append(f"{name}: the iOS script was not in the page.")
        if not r.get("viewport"):
            problems.append(f"{name}: no viewport tag, so iOS lays the page out 980 px wide.")
        if not r.get("vw") or r["vw"] > 500:
            problems.append(f"{name}: laid out {r.get('vw')} px wide instead of the iPhone's width.")
        if r.get("scale") not in (None, 1, 1.0):
            problems.append(f"{name}: shown at scale {r.get('scale')} instead of 1.")
        if (r.get("scrollWidth") or 0) > (r.get("vw") or 0) + 1:
            problems.append(f"{name}: the page is {r.get('scrollWidth')} px wide on a {r.get('vw')} px screen.")
        if r.get("overflowing"):
            problems.append(f"{name}: past the right edge: {r['overflowing']}")
        if r.get("smallText"):
            problems.append(f"{name}: {r['smallText']} texts are smaller than 11 px.")

    # The page's alert() comes 2.5 s after it loads: in the box ios_bridge.js
    # draws, or, when it came before the script was in, in the app's own box.
    alert_text = "File uploaded successfully!"
    alerts = [r for r in reports if r.get("page") == "portal-alert"]
    if not alerts:
        problems.append("The alert page did not report (was it opened?).")
    elif alerts[0].get("dialog") == alert_text:
        print(f"\nAlert: shown by the iOS script in the page: {alert_text!r}")
    elif f"ALERT {alert_text}" in log:
        print(f"\nAlert: came before the iOS script was in; shown by the app itself: {alert_text!r}")
    else:
        problems.append(f"The page's alert() was not shown (box text: {alerts[0].get('dialog')!r}).")

    uploads = [r for r in reports if r.get("page") == "upload-result"]
    sent = re.search(r"UPLOADED ci_upload\.csv (\d+) bytes", log)
    if not sent:
        problems.append("The app did not stream the test dataset into the upload page.")
    elif not uploads:
        problems.append("The upload page did not report the dataset (was it opened?).")
    else:
        got = uploads[-1]
        print(f"\nUpload: the app sent {sent.group(1)} bytes; the page's file input got {got}")
        if got.get("error") or got.get("name") != "ci_upload.csv" or got.get("size") != int(sent.group(1)):
            problems.append(f"The dataset did not arrive whole in the page's file input: {got}")

    print("\nApp log:")
    print("  " + ("\n  ".join(log.splitlines()) if log else "(empty)"))
    if "CONNECT screen" not in log:
        problems.append("With no server running, the app did not show its connection screen.")
    if "CONNECTED http://127.0.0.1:8000" not in log:
        problems.append("The app did not connect to the server at 127.0.0.1:8000.")
    if "READY http://127.0.0.1:8000/" not in log:
        problems.append("No portal page reported that the iOS script was running.")
    for name in FILES:
        if f"FILE {name} " not in log:
            problems.append(f"{name} did not reach the share sheet.")
    # The test page's own address has "/download" in it, like a file's.
    for m in re.finditer(r"DOWNLOAD (http://127\.0\.0\.1:8000/download-test/\S*)", log):
        if f"PAGE {m.group(1)}" not in log:
            problems.append(f"The page {m.group(1)} was taken for a file, not left on screen.")

    if screens_path:
        lines = Path(screens_path).read_text(encoding="utf-8").split("\n") if Path(screens_path).exists() else []
        screens = [line.split() for line in lines if len(line.split()) == 3]
        print("\nScreenshots (screen_check.py):")
        print("  " + ("\n  ".join(" ".join(s) for s in screens) if screens else "(none)"))
        if not screens:
            problems.append("No screenshot was checked.")
        for scene, kind, seen in screens:
            if seen == "yes":
                continue
            if kind == "app":
                problems.append(f"The {scene} screenshot never showed the app's screen (a blank page).")
            else:
                problems.append(f"{scene}: the share sheet did not come up on screen.")

    if problems:
        print("\nProblems:")
        for p in problems:
            print(f"::error::{p}")
        return 1
    print("\nRESULT: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
