# Sell 2 Ship for iOS

The team's Sell-2-Ship mobile app on iPhone. `src/main.py` is the team's Android app
(`QuantellixApp-main/src/main.py`) with what iOS needs; every line that differs is marked
`iOS:`.

As on Android, the app shows the Sell-2-Ship portal of the Sell-2-Ship server, in the portal's
app mode (`?app_shell=1`). Every ML model, English text, number, chart and PDF comes from that
server, so they are the same as on Android and on the desktop.

| Same as Android | |
|---|---|
| Pages | License login, Solutions Workspace, Marketplace (G1–G10, E1–E11, F1–F12, S1–S5) with the sample dashboards, AI Assistant Chatbot with its Outputs drawer (View EDA, Master Dataset, Agentic Summary, SXI Dashboards), My Account and Credits |
| Bottom bar | Back, Workspace, Market, Chatbot, Account, Upload (CSV/Excel), Server: same icons, colours and labels |
| Server Connection screen | "Sell 2 Ship Server Connection", the "Sell-2-Ship Server URL" field, Connect, PC Wi-Fi (192.168.1.4) |
| Datasets | The Chatbot's attach button and Upload open the file picker (CSV, XLSX, XLS, up to 50 MB) and stream the file into the Chatbot |

## What iOS adds

| | |
|---|---|
| Server address | In the iOS Simulator the app finds the server on the Mac by itself (`127.0.0.1:8000`). The connection screen has "Simulator (127.0.0.1)" where Android has "Emulator (10.0.2.2)". On an iPhone, type the computer's Wi-Fi address once; the app keeps it. |
| Fits the iPhone screen | `src/ios_bridge.js` runs in every page. It makes sure nothing runs past the right edge of the screen. For example: the three cards of E2 "Current vs Target Forecast Variance" stack; the G3 Short/Mid/Long Term values fit; the G6, G7 and C1 heading "Top 3 Decision Nodes — Key Insights & Recommendations" wraps. Pages without a viewport tag (the EDA report) are laid out at the phone's width instead of 980 px, and the Marketplace sample dashboards fit inside their frames. |
| Dialogs | The iOS web view shows no `alert()` or `confirm()` boxes on its own; the script draws them in the page. Without it, "Start New / Restart" and Sign out would do nothing. An `alert()` that comes before the script is in (a page's first seconds on a slow phone) is shown by the app itself, in the same kind of box. |
| Downloads | EDA PDF, Master Dataset CSV, solution PDFs, segment CSVs and sanity-check Excel files open the iOS share sheet (Save to Files, AirDrop, Mail, Numbers...). Android hands them to the browser; Flet 1.1.4 has no `page.launch_url`, so that does not work there. |
| Back | iPhones have no Back key: the bar's Back button goes back, or to the Workspace. |
| Plain http | Allowed for the server on the Mac or the Wi-Fi (`pyproject.toml`), as `usesCleartextTraffic` does on Android. iOS asks once for Local Network access. |

The app holds no keys or passwords.

## Checked

- **Unit tests** (`tests/test_app.py`, 46 tests): the same pages, bar, texts and download links
  as Android, the server address, downloads, uploads in pieces, Back, and the connection screen.
- **The real portal at iPhone sizes**, in WebKit (Safari's engine) with the script in the page,
  at 375 px (iPhone SE), 393 px, 402 px (iPhone 16 Pro) and 430 px (Pro Max). Pages checked:
  Workspace, Marketplace, Chatbot, My Account, Buy Credits, Credit Ledger, Terms, Support
  History, sample dashboards, and the E2, G1, G2, G3, G6 and G7 dashboards, consoles and
  Agentic Summaries. Nothing is past the right edge on any of them.
- **CI** (`.github/workflows/sell2ship-ios.yml`) on a GitHub Mac: builds the app and opens it in
  the iOS Simulator. It shows the Server Connection screen when no server answers. Then it opens
  made-up test pages (`ci/mock_portal.py`; the Sell-2-Ship server is not in this repository).
  On them it checks: the pages fit, `alert()` shows, downloads reach the share sheet, and an
  upload arrives whole in the page's file input (`ci/check_results.py`). Each screenshot is
  retaken until it shows what it should (`ci/screen_check.py`): the app's own screen, not the
  blank page before its first frame, and the share sheet for each download. Those test-page
  screenshots are not uploaded: they are not the app's real screens. The artifact
  `Sell2Ship-ios-check-results` holds the results, the app's log and its connection screen.

## Build (Mac with Xcode 26 or later)

```bash
python3 -m pip install flet==1.1.4 flet-webview==1.1.4
./sell2ship_ios/build_ios.sh simulator        # sell2ship_ios/build/ios-simulator/*.app
IOS_TEAM_ID=ABCDE12345 ./sell2ship_ios/build_ios.sh ipa   # for registered iPhones
```

Tests, on any computer:

```bash
PYTHONPATH=sell2ship_ios/src python -m unittest discover -s sell2ship_ios/tests
```

## Run

1. Start the Sell-2-Ship server as for the Android app, on `0.0.0.0:8000` (Windows:
   `run_quantellix_app.bat`; the Mac test package has `run_server_mac.sh`).
2. In the Simulator, open Sell 2 Ship. It connects to the Mac's server by itself.
3. On an iPhone, open the app. When it shows the Server Connection screen, type the computer's
   address, for example `http://192.168.1.20:8000`, and tap Connect. The iPhone must be on the
   same Wi-Fi as the computer. The Server button (the last one in the bar) opens that screen
   again later.
