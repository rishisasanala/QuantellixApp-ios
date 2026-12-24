"""A TEST PAGE server for the iOS Simulator checks in CI. NOT the Sell-2-Ship portal.

The real Sell-2-Ship server is not in this repository, so this one serves
made-up pages with the same kinds of problems on a phone as the portal's, the
portal's kinds of download links, and records what each page measured in the
app's web view. Every page says at the top, in red, that it is a test page, so
that no screenshot of it can be taken for the app's real screens.

  /portal/                         portal page with a viewport tag
                                   (?alert=1: it shows an alert() after loading)
  /api/eda/view/demo               EDA report: no viewport tag, wide grid,
                                   wide table, wide chart, "Download as PDF"
                                   that calls window.print() (?autoprint=1)
  /portal/dashboard/demo           dashboard: a 415 px grid column, a decision
                                   tree drawn in SVG, a feature table
  /download-test/?kind=server      clicks a server download link (CSV)
  /download-test/?kind=blob        makes a CSV in the page and downloads it
  /upload-test/                    the Chatbot's file input and the portal's
                                   file bridge (__s2sBeginFile...): the app
                                   streams a dataset into it (CI upload check)
  /api/master/download/demo        CSV with its file name (Content-Disposition)
  /api/eda/download-pdf/demo       PDF with its file name
  POST /layout                     a page's measurements, kept in LAYOUT_LOG

usage: python mock_portal.py <port> <layout log file>
"""
from __future__ import annotations

import http.server
import json
import sys
import threading
import time

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
LAYOUT_LOG = sys.argv[2] if len(sys.argv) > 2 else "layout.jsonl"
LOCK = threading.Lock()

MASTER_CSV = (
    "user_id,total_sessions,engagement_time,add_to_carts,scroll_depth,cart_abandonment,device,is_converted,revenue\n"
    + "".join(f"USR_{i:04d},{3 + i % 7},{120 + i * 3},{i % 4},{40 + i % 50},{i % 2},mobile,{i % 2},{(i * 7.31) % 400:.2f}\n" for i in range(1, 41))
)


def make_pdf(text: str) -> bytes:
    """A small, valid one-page PDF."""
    stream = f"BT /F1 18 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for n, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


# Sent by every page 6 s after it loads: what the app's web view shows.
REPORTER = """
<script>
setTimeout(function () {
  var vw = window.innerWidth, over = [], small = 0, texts = 0;
  var all = document.body.getElementsByTagName('*');
  for (var i = 0; i < all.length; i++) {
    var el = all[i], r = el.getBoundingClientRect();
    if (!r.width || !r.height) continue;
    // A table made to scroll sideways in its card is meant to be wider.
    var scrolls = el.closest('.s2s-ios-scroll-x');
    if (!scrolls && r.right > vw + 1 && r.left < vw - 1) over.push(el.tagName + (el.className && el.className.baseVal === undefined ? '.' + el.className : ''));
    if (el.children.length === 0 && (el.textContent || '').trim()) {
      texts++;
      if (parseFloat(getComputedStyle(el).fontSize) * (window.visualViewport ? visualViewport.scale : 1) < 11) small++;
    }
  }
  var data = {
    page: document.body.getAttribute('data-page'),
    vw: vw,
    scrollWidth: document.documentElement.scrollWidth,
    scale: window.visualViewport ? visualViewport.scale : null,
    viewport: !!document.querySelector('meta[name=viewport]'),
    bridge: !!window.__S2S_IOS__,
    dialog: (function () {
      var host = document.querySelector('[data-s2s-ios-dialog]');
      var msg = host && host.shadowRoot && host.shadowRoot.querySelector('.msg');
      return msg ? msg.textContent : null;
    })(),
    overflowing: over.slice(0, 10),
    smallText: small,
    texts: texts
  };
  var x = new XMLHttpRequest();
  x.open('POST', '/layout');
  x.setRequestHeader('Content-Type', 'application/json');
  x.send(JSON.stringify(data));
}, 6000);
</script>
"""

STYLE = """
<style>
body{margin:0;font-family:-apple-system,Helvetica,Arial,sans-serif;background:#f8fafc;color:#0f172a}
.topbar{display:flex;flex-wrap:nowrap;align-items:center;gap:16px;padding:14px 24px;background:#0b1730;color:#fff}
.topbar .brand{font-size:22px;font-weight:700;white-space:nowrap}
.topbar a{color:#cbd5e1;text-decoration:none;white-space:nowrap}
.card{background:#fff;border:1px solid #e2e8f0;border-radius:16px;padding:18px;margin:16px}
.kpis{display:grid;grid-template-columns:repeat(4,240px);gap:16px;margin:16px}
.kpi{background:#fff;border:1px solid #e2e8f0;border-radius:14px;padding:16px}
.kpi .v{font-size:28px;font-weight:700}
table{border-collapse:collapse}
th,td{border:1px solid #e2e8f0;padding:10px 18px;text-align:left;white-space:nowrap}
.ci-banner{background:#b91c1c;color:#fff;font-weight:700;font-size:15px;line-height:1.35;padding:10px 14px;text-align:center}
.btn{display:inline-block;background:#2563eb;color:#fff;border-radius:10px;padding:12px 18px;text-decoration:none;border:0;font-size:16px}
</style>
"""


BANNER = (
    "<div class='ci-banner'>CI TEST PAGE: not the Sell-2-Ship portal. "
    "Made up for the automatic iOS checks only.</div>"
)


def page(name: str, title: str, body: str, viewport: bool = True, extra_head: str = "") -> bytes:
    meta = '<meta name="viewport" content="width=device-width, initial-scale=1">' if viewport else ""
    return (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'>{meta}<title>{title}</title>{STYLE}{extra_head}</head>"
        f"<body data-page='{name}'>{BANNER}{body}{REPORTER}</body></html>"
    ).encode()


def portal_home(with_alert: bool = False) -> bytes:
    # ?alert=1: the page shows an alert() after loading, as the portal does for
    # upload errors; the iOS web view only shows it through ios_bridge.js.
    script = "<script>setTimeout(function(){ alert('File uploaded successfully!'); }, 2500);</script>" if with_alert else ""
    return page(
        "portal-alert" if with_alert else "portal",
        "Sell 2 Ship",
        script + """
<div class="topbar"><span class="brand">sriya.ai</span><a href="/portal/">Workspace</a><a href="/portal/">Marketplace</a><a href="/portal/">AI Assistant</a></div>
<div class="card"><h1>Solutions Workspace</h1>
<p>Test page for the iOS Simulator checks (not the real portal).</p>
<p><a class="btn" href="/api/eda/view/demo">View EDA</a> <a class="btn" href="/portal/dashboard/demo?solution=c1" target="_blank">SXI Dashboard</a></p>
<p><a href="/api/master/download/demo" download>Download CSV</a> · <a href="https://example.com/help" target="_blank">Help</a> · <a href="mailto:support@example.com">Mail</a></p>
<p><label>Attach dataset <input type="file" accept=".csv,.xlsx,.xls"></label></p></div>
""",
    )


def eda_report(autoprint: bool) -> bytes:
    rows = "".join(
        f"<tr><td>feature_{i}</td><td>Numeric</td><td>{100 + i * 3}</td><td>{i * 1.7:.2f}</td><td>{i * 0.4:.2f}</td>"
        f"<td>{i}</td><td>{i * 9}</td><td>{0.01 * i:.2f}</td><td>{'Normal' if i % 2 else 'Right skewed'}</td></tr>"
        for i in range(1, 9)
    )
    chart = (
        "<svg width='900' height='260' viewBox='0 0 900 260' xmlns='http://www.w3.org/2000/svg'>"
        + "".join(f"<rect x='{30 + i * 85}' y='{230 - (i * 37) % 200}' width='60' height='{(i * 37) % 200}' fill='#2563eb'/>" for i in range(10))
        + "</svg>"
    )
    script = "<script>setTimeout(function(){ window.print(); }, 4000);</script>" if autoprint else ""
    return page(
        "eda",
        "EDA Report",
        f"""
<div class="topbar"><span class="brand">sriya.ai</span><span>Exploratory Data Analysis Report: sample_ecommerce.csv</span>
<button class="btn" onclick="window.print()">Download as PDF</button></div>
<div class="kpis"><div class="kpi">Rows<div class="v">300</div></div><div class="kpi">Columns<div class="v">10</div></div>
<div class="kpi">Missing values<div class="v">0.0%</div></div><div class="kpi">Duplicate rows<div class="v">0</div></div></div>
<div class="card"><h2>Column statistics</h2><table><tr><th>Column</th><th>Type</th><th>Count</th><th>Mean</th><th>Std</th>
<th>Min</th><th>Max</th><th>Missing %</th><th>Distribution</th></tr>{rows}</table></div>
<div class="card"><h2>Revenue distribution</h2>{chart}</div>
<div class="card"><p>Longest identifier: user_engagement_time_seconds_rolling_average_over_thirty_days_normalised</p></div>
{script}
""",
        viewport=False,
    )


def dashboard() -> bytes:
    nodes = "".join(
        f"<rect x='{20 + i * 170}' y='{40 + (i % 2) * 90}' width='150' height='60' rx='8' fill='#e0e7ff'/>"
        f"<text x='{30 + i * 170}' y='{75 + (i % 2) * 90}' font-size='14'>is_converted &lt;= 0.5</text>"
        for i in range(4)
    )
    tree = f"<svg width='700' height='220' viewBox='0 0 700 220' xmlns='http://www.w3.org/2000/svg'>{nodes}</svg>"
    features = "".join(
        f"<tr><td>{n}</td><td>{v}</td><td>{v / 100:.4f}</td></tr>"
        for n, v in (("Is Converted", 56.89), ("Engagement Time", 9.27), ("Cart Abandonment", 8.23), ("Add To Carts", 7.28), ("Device", 6.84))
    )
    return page(
        "dashboard",
        "SXI Dashboard",
        f"""
<style>.section.grid{{display:grid;grid-template-columns:415px 1fr;gap:18px;margin:16px}}</style>
<div class="topbar"><span class="brand">C1 · Improving revenue</span><a href="/portal/">Back to Chatbot</a></div>
<div class="section grid">
<div class="card"><h3>Decision Tree</h3>{tree}</div>
<div class="card"><h3>Feature Importance</h3><table><tr><th>Feature</th><th>Importance %</th><th>Contribution %</th></tr>{features}</table></div>
</div>
""",
    )


def download_test(kind: str) -> bytes:
    if kind == "blob":
        script = """
setTimeout(function () {
  var blob = new Blob(['segment,customers\\nHigh value,42\\nAt risk,17\\n'], {type: 'text/csv'});
  var a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'segment_customers.csv';
  a.click();
}, 4000);"""
    else:
        script = "setTimeout(function () { document.getElementById('dl').click(); }, 4000);"
    return page(
        "download-" + kind,
        "Download test",
        f"""<div class="card"><h2>Download test ({kind})</h2>
<a id="dl" class="btn" href="/api/master/download/demo" download>Download Master Dataset CSV</a></div>
<script>{script}</script>""",
    )


def upload_test() -> bytes:
    # The same steps as the portal's file bridge (portal/static/js/mobile_app.js):
    # the app sends the file in base64 pieces, the page makes a File of it and
    # puts it in the Chatbot's file input (DataTransfer), as a pick would.
    script = """
var chunks = [], meta = null;
window.__s2sBeginFile = function (name, mime) { chunks = []; meta = {name: name, mime: mime}; };
window.__s2sAppendChunk = function (piece) { if (piece) chunks.push(piece); };
window.__s2sCommitFile = function () {
  var result = {page: 'upload-result'};
  try {
    var bin = atob(chunks.join('')), bytes = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    var dt = new DataTransfer();
    dt.items.add(new File([bytes], meta.name, {type: meta.mime}));
    var input = document.getElementById('fileAttachInput');
    input.files = dt.files;
    input.dispatchEvent(new Event('change', {bubbles: true}));
  } catch (err) {
    result.error = String(err);
    report(result);
  }
};
function report(data) {
  var x = new XMLHttpRequest();
  x.open('POST', '/layout');
  x.setRequestHeader('Content-Type', 'application/json');
  x.send(JSON.stringify(data));
}
document.getElementById('fileAttachInput').addEventListener('change', function (ev) {
  var f = ev.target.files && ev.target.files[0];
  document.getElementById('picked').textContent = f ? f.name + ' (' + f.size + ' bytes)' : 'none';
  report({page: 'upload-result', name: f ? f.name : null, size: f ? f.size : null, type: f ? f.type : null});
});"""
    return page(
        "upload",
        "Upload test",
        f"""<div class="card"><h2>Upload test</h2>
<p><label>Attach dataset <input type="file" id="fileAttachInput" accept=".csv,.xlsx,.xls"></label></p>
<p>Attached: <b id="picked">none</b></p></div>
<script>{script}</script>""",
    )


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 - http.server API
        path, _, query = self.path.partition("?")
        if path == "/favicon.ico":
            self.send(200, b"\x00\x00\x01\x00", "image/x-icon")
        elif path in ("/", "/portal/", "/portal/workspace/", "/portal/marketplace/", "/portal/chatbot", "/portal/account/"):
            self.send(200, portal_home("alert=1" in query), "text/html; charset=utf-8")
        elif path == "/api/eda/view/demo":
            self.send(200, eda_report("autoprint=1" in query), "text/html; charset=utf-8")
        elif path == "/portal/dashboard/demo":
            self.send(200, dashboard(), "text/html; charset=utf-8")
        elif path == "/download-test/":
            self.send(200, download_test("blob" if "kind=blob" in query else "server"), "text/html; charset=utf-8")
        elif path == "/upload-test/":
            self.send(200, upload_test(), "text/html; charset=utf-8")
        elif path == "/api/master/download/demo":
            self.send(200, MASTER_CSV.encode(), "text/csv", 'attachment; filename="master_dataset.csv"')
        elif path == "/api/eda/download-pdf/demo":
            self.send(200, make_pdf("sriya.ai EDA Report"), "application/pdf", 'attachment; filename="sriya.ai_EDA_Report_demo.pdf"')
        else:
            self.send(404, b"Not found", "text/plain")

    def do_POST(self):  # noqa: N802 - http.server API
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path.startswith("/layout"):
            try:
                data = json.loads(body or b"{}")
            except ValueError:
                data = {"error": "bad json"}
            data["time"] = time.strftime("%H:%M:%S")
            data["agent"] = self.headers.get("User-Agent", "")
            with LOCK, open(LAYOUT_LOG, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(data) + "\n")
            print("LAYOUT", json.dumps(data), flush=True)
        self.send(204, b"", "text/plain")

    def send(self, code, body, ctype, disposition=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        if disposition:
            self.send_header("Content-Disposition", disposition)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def log_message(self, fmt, *args):
        print(time.strftime("%H:%M:%S"), self.address_string(), fmt % args, flush=True)


if __name__ == "__main__":
    server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Mock Sell-2-Ship portal on http://127.0.0.1:{PORT}", flush=True)
    server.serve_forever()
