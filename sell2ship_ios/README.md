# Sell 2 Ship for iOS

The Sell-2-Ship (Quantellix) desktop version on iPhone. It works the same way as the team's
Android app (`QuantellixApp-main/src/main.py`): the app shows the Sell-2-Ship portal of the
Sell-2-Ship server running on a computer. Every screen, English text, ML model (SXI ensemble,
XGBoost, decision trees), number, chart and PDF comes from that server, so they are the same
as in the desktop version.

The screens:

- licence login
- Solutions Workspace
- Marketplace (G1–G10, E1–E11, F1–F12, S1–S5) with the sample dashboards
- AI Assistant Chatbot, with its Outputs drawer: View EDA, Master Dataset CSV, Agentic Summary
  and the SXI dashboards
- My Account and the credit ledger

The bottom bar matches Android: Back, Workspace, Market, Chatbot, Account, Upload, Server.

## What the iOS app adds

| | |
|---|---|
| Server address | In the iOS Simulator the app finds the server on the Mac by itself (`127.0.0.1:8000`). On an iPhone you type the computer's Wi-Fi address once, and the app keeps it. |
| Fits the iPhone screen | `src/ios_bridge.js` runs in every page: it lays the page out at the phone's width and fits grids, cards, tables, charts and long words to the screen. No text runs past the right edge. Wide tables with many columns scroll sideways inside their card. The same happens inside the frames that hold the Marketplace sample dashboards, and each frame grows to show its whole dashboard. A text the phone would cut short with "…" (such as a long dataset name) is shown in full on two lines. |
| Datasets | The Chatbot's attach button and Upload in the bottom bar both open the iOS file picker (CSV, XLSX, XLS, up to 50 MB). |
| Downloads | EDA PDF, Master Dataset CSV, solution PDFs and sanity-check Excel files open the iOS share sheet: Save to Files, AirDrop, Mail, Numbers and so on. The EDA report's "Download as PDF" button gets the server's PDF of the report, because iOS web views cannot print. |
| Other sites | Help links and mail links open in Safari or Mail. |

The app holds no keys or passwords.

## Checked so far

These checks ran in WebKit (Safari's engine) at iPhone 13 mini (375 px) and iPhone 15 Pro Max
(430 px) sizes, against the desktop version's server:

- **Page width.** The workspace, marketplace, chatbot, account, dashboard, EDA report, agentic
  summary and sample dashboard pages are all exactly the phone's width, at scale 1, with
  nothing past the right edge. All 26 Marketplace samples were checked, including the
  dashboards inside their frames.
- **EDA report before the fix.** It was laid out 980 px wide and shrunk to 0.38, so its text was
  about 4 px.
- **A full chatbot run with the script in the page.** C1, `sample_ecommerce.csv`, target
  revenue, Increase by 20%, Manual, Optimize All Levers. Result: SXI score 4.97 → 5.43 and target
  KPI 39.67$ → 47.6$ (+20.0%), the same values as the desktop. The Outputs drawer works.

CI (`.github/workflows/sell2ship-ios.yml`) does the following on a GitHub Mac:

1. builds the app;
2. opens it in the iOS Simulator against a stand-in portal (`ci/mock_portal.py`);
3. checks that pages fit and that downloads reach the share sheet (`ci/check_results.py`);
4. keeps screenshots and the Simulator app as artifacts.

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

1. Start the Sell-2-Ship server, as for the desktop version, on `0.0.0.0:8000`. The Mac test
   package has `run_server_mac.sh` for this.
2. In the Simulator, open Sell 2 Ship. It connects to the Mac's server by itself.
3. On an iPhone, open the app and type the address the server script shows, for example
   `http://192.168.1.20:8000`. The iPhone must be on the same Wi-Fi as the computer, and iOS asks
   once to allow Local Network access.
