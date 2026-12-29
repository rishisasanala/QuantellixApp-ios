# SriyaAI for iOS

The iOS app is built from the same Flet project as the Android APK. Analysis, exports and chat run on the same code. The iOS changes are in separate files:

| File | Purpose |
|---|---|
| `src/main_ios.py` | iOS entry point. It is a copy of `src/main.py` with each change marked `iOS:` |
| `src/presentation_ios.py` | iOS visual design ("Aurora"): same result data as `presentation.py`, new look |
| (no splash image) | The loading screen shows the app icon (`src/assets/icon.png`) on dark blue, as on Android |
| `tools/build_ios.sh` | Build script for macOS |
| `tests/test_ios.py` | Tests for the iOS entry point |

Compare the two apps:

```sh
git diff --no-index src/main.py src/main_ios.py
```

## What differs from Android

- **Its own design ("Aurora"):** follows Apple's Human Interface Guidelines. Large titles, a gradient hero card, workflows as an inset grouped list (like iOS Settings), iMessage-style chat with suggestion chips, a scrolling segmented tab strip, metric tiles and feature bars in the results, iOS-style filled buttons and haptics. The workflows and analysis are the same as on Android.
- **Provider key:** handled exactly like Android, in the background with no key screen. The app reads `SRIYA_PROVIDER_API_KEY` or a key built into the app (`assets/provider-key.txt`, see *Demo build* below). Without a key, the analysis still runs; only the AI-written parts (Agentic Summary narration and chat answers) are off.
- **XGBoost, as on Android:** Android ships XGBoost 3.1.2, and the Decision Tree driver weights depend on it. `tools/build_ios.sh simulator` builds the same version for the iOS Simulator (a few minutes, once; it needs `cmake`, e.g. `brew install cmake`, and it is cached in `.cache/`), then `tools/package_ios_xgboost.py` stages it in `src/xgboost` for the build only. A real-iPhone build (`ipa`) cannot load it and uses scikit-learn's GradientBoosting instead, so its Decision Tree percentages differ slightly. `SKIP_XGBOOST=1` builds without it.
- **Same workflows, values and text as Android:** `main_ios.py` keeps Android's workflow code line for line, and `tests/test_ios.py` checks that every result tab shows exactly the same values and text as the Android views for the same analysis.
- **License sign-in, credits and My Account, as on Android:** the app opens on Android's sign-in screen (`src/license_login.py`, shared and unchanged, in Android's colors). Credits come from the same hosted service (`src/credits.py`, shared). As on Android, the server is `https://sell2ship-render.onrender.com` unless `SRIYA_LICENSE_PORTAL_URL` or `src/assets/license-portal-url.txt` (added at build time) names another HTTPS origin: each successful analysis spends 1 credit, and the account screens (My Account, Credit Ledger, Buy Credits) have Android's text and buttons, with iOS buttons. The sign-in is remembered in the app's private Application Support folder (Android: `no_backup`) until **Sign Out**. Reports are also kept on the phone for My Account. As on Android, **My Account** is the blue button next to Sign Out at the top, and each saved run opens with one **View Solution** button into a page with the run's name and date and the result tabs (Agentic Summary included).
- **HTTPS certificates:** Python on iOS may not find a system certificate store, so the iOS build adds `certifi` (`[tool.flet.ios]` in `pyproject.toml`) and the app verifies servers with it.
- **Buy Credits on a real App Store release:** the button opens Stripe Checkout in Safari, as on Android. Apple's App Store rules generally require in-app purchase for digital credits, so check this before an App Store submission. It does not affect simulator, Xcode or TestFlight testing.

## Build paths

| Path | Needs | Result |
|---|---|---|
| A. GitHub Actions (cloud Mac) | A GitHub push | Simulator app and screenshots of it running |
| B. A Mac, simulator | Mac and Xcode | The app running in the iPhone Simulator |
| C. A Mac, real iPhone | Mac, Xcode, **free** Apple ID | The app on your iPhone (re-install every 7 days) |
| D. Shareable `.ipa` | Paid Apple Developer account | Install on any registered iPhone or TestFlight |

### A. GitHub Actions

`.github/workflows/ios.yml` runs on every push to `main`, `ios-app` or `mac-version`, and on demand from the **Actions** tab (**iOS build**, then **Run workflow**). The steps are in `.github/workflows/ios-build.yml`. It builds on an Apple-chip Mac (`macos-15`); if GitHub has none free ("The job was not acquired by Runner"), it builds again on an Intel Mac (`macos-15-intel`), whose artifacts end in `-intel`. It does the following:

1. Installs the dependencies from `pyproject.toml` and runs all tests.
2. Builds XGBoost 3.1.2 for the iOS Simulator (cached after the first run), then runs `flet build ios-simulator`.
3. Boots an iPhone Simulator, installs and launches the app, and fails if the app crashes.
4. Opens six screens and saves screenshots: `login` (the sign-in screen), `home`, `form` (Sell 2 Ship setup), `other` (Other target suggestions for the sample data), `results` (Sell 2 Ship sample data with E4 chosen, then Run analysis) and `account` (My Account). `results-log.txt` records `RESULT: ok`, `XGBOOST: 3.1.2` and `TLS: ok` (a verified HTTPS connection to www.apple.com). The app opens a screen when it is launched with `SRIYA_UI_SCENE`; this has no effect in normal use. Except `login`, the scenes sign in as a CI test account (`ci-test@example.com`) with offline credit replies, so the balances in those screenshots are test values: CI never calls SriyaAI's license or credit service, never creates a license and never spends a credit.
5. Uploads `SriyaAi-ios-simulator` (the zipped `.app`) and `SriyaAi-ios-screenshots`.

The first run takes about 30–45 minutes because Flet downloads Flutter. Later runs use the cache. macOS minutes count 10× against the free private-repo allowance, so roughly 200 Mac minutes a month are free.

### B. A Mac, simulator

One-time setup:

```sh
xcode-select -p || xcode-select --install          # command line tools
sudo xcode-select -s /Applications/Xcode.app       # Xcode 26 or later, from the App Store
xcodebuild -downloadPlatform iOS                   # iOS simulator runtime
brew install cocoapods python@3.12
python3.12 -m venv .venv && source .venv/bin/activate
python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml','rb'))['project']['dependencies']))" > /tmp/req.txt
pip install -r /tmp/req.txt
```

Build and run:

```sh
chmod +x tools/build_ios.sh
PYTHON=python ./tools/build_ios.sh simulator
open -a Simulator
xcrun simctl install booted build/ios-simulator/*.app
xcrun simctl launch booted com.sriyaai.app
```

The simulator app can also be downloaded from GitHub Actions instead: unzip `SriyaAi-simulator.zip` and drag the `.app` onto the Simulator window. Builds from the cloud are for Apple Silicon Macs.

### Demo build (key built in, no key screen)

For presentations. The agent runs in the background with the key built in:

```sh
SRIYA_DEMO_KEY="sk-..." PYTHON=python ./tools/build_ios.sh simulator
```

The key is written to `src/assets/provider-key.txt` (git-ignored) only for the build, then deleted. It is still inside the built app, and anyone who has the app can extract it. So:

- Use a **separate demo key** with a **monthly spending limit** set in the OpenAI dashboard.
- Build it on the presenting Mac only. Don't share the built app or upload it anywhere.
- Revoke the key after the presentation.

Builds without `SRIYA_DEMO_KEY`, including the GitHub Actions build, have no key: the analysis runs, the AI-written parts are off.

### C. A Mac, real iPhone (free Apple ID)

1. Run path B once, so Flet generates the Xcode project.
2. Open `build/flutter/ios/Runner.xcworkspace` in Xcode.
3. Select **Runner**, then **Signing & Capabilities**. Under **Team**, add your Apple ID (Personal Team). If Xcode reports a conflict, change the bundle ID to a unique one, for example `com.yourname.sriyaai`.
4. Connect the iPhone and select it as the run destination. On the iPhone, turn on **Settings › Privacy & Security › Developer Mode**.
5. Press **Run**. On the iPhone, trust the developer under **Settings › General › VPN & Device Management**.

Apps signed by a free account expire after 7 days. Press **Run** again to renew.

### C2. No Mac: unsigned `.ipa` from GitHub Actions, installed from Windows (free Apple ID)

1. In the **Actions** tab, open **iPhone build (unsigned ipa)** and click **Run workflow** (`.github/workflows/ios-iphone.yml`, which runs `./tools/build_ios.sh ipa-unsigned`).
2. Download the **SriyaAi-iphone-ipa** artifact and unzip it once to get `SriyaAi-unsigned.ipa`.
3. On Windows, install iTunes and iCloud from apple.com (not the Microsoft Store) and Sideloadly (sideloadly.io).
4. Connect the iPhone by USB, unlock it and tap **Trust**. In Sideloadly, select the iPhone, drag in the `.ipa`, enter an Apple ID and click **Start**.
5. On the iPhone, trust the Apple ID under **Settings › General › VPN & Device Management**, then turn on **Settings › Privacy & Security › Developer Mode** and restart.

Apps signed by a free Apple ID expire after 7 days; install again with Sideloadly to renew. XGBoost is not in a real-iPhone build: iOS loads only code signed inside the app, so the engine uses its GradientBoosting fallback, and Decision Tree driver weights can differ slightly from Android.

### D. Shareable `.ipa` (paid account)

```sh
IOS_TEAM_ID=ABCDE12345 PYTHON=python ./tools/build_ios.sh ipa
```

Register each test iPhone's UDID in the Apple Developer portal and install an Ad Hoc provisioning profile for `com.sriyaai.app` (change it with `BUNDLE_ID=`). For TestFlight, set `IOS_EXPORT_METHOD=app-store-connect`.

## Troubleshooting

- **`No visible @interface for 'NSProcessInfo' declares the selector 'isiOSAppOnVision'`:** Xcode is older than 26. Flet 1.1.4's plugins need the iOS 26 SDK. Update Xcode (it needs macOS 15.6 or later).

- **A package fails to install during `flet build`:** iOS builds can't compile packages from source. Every dependency needs an iOS wheel on Flet's index (pypi.flet.dev). Check the failing package and version in the log.
- **`No .app found` in CI:** open the "Test and build" step log. The Flutter or Xcode error is just above the end.

## Test

```sh
python tools/bundle_shell.py ../shell_v1_3
SRIYA_TEST_SHELL=1 PYTHONPATH=src python -B -m unittest discover -s tests -v
```
