# SriyaApp

SriyaAI is a Flet Android app for running Sell‑2‑Ship analysis on a phone. Use **Sell 2 Ship** to select a catalogue solution or **Other** to choose a custom target and an increase or decrease goal. Upload CSV or Excel up to 50 MB with fewer than 20,000 rows.

Results appear in **EDA**, **Score**, **Correlation Chart**, **Decision Tree**, **Predictions**, **Improve**, and **Agentic Summary**. Charts support pinch zoom, pan, and fit. Export PDFs and the master dataset from the applicable views.

## Run locally

Use the existing Conda environment and bundled analytics runtime.

```bash
conda activate sriyaai
python src/main.py
```

The current desktop reference is `../Sell-2-Ship-final`. The app's bundled analytics are in `src/shell_runtime/`. Review differences before using `tools/bundle_shell.py`, as it rewrites that bundle and its patch anchors may differ between desktop revisions.

## Sign-in, credits, and history

The app runs analysis on the device. Sign-in, shared credits, Stripe checkout, and desktop report history call the Sell‑2‑Ship HTTPS API. The app selects the origin in this order.

1. `SRIYA_LICENSE_PORTAL_URL` in the process environment.
2. The optional `src/assets/license-portal-url.txt` asset included at build time.
3. The default Render origin, `https://sell2ship-render.onrender.com`.

The latest tested APK uses an ngrok HTTPS origin that forwards to Sell‑2‑Ship on the Mac. Keep both services running for shared account data. For Render, deploy the matching backend API and use the same Neon database and branch as the desktop. An earlier Render build authenticated but showed zero credits for an account with a positive desktop balance. The cause is still unverified. Saved desktop reports also require access to the archived files.

**My Account → Your Dashboards (History)** combines credit history with reports saved on the phone. Tap **View Solution** to open a report, including its Agentic Summary. Phone-generated reports can reopen offline on that device. Desktop views depend on the server's archive.

## Build and install Android

Use Java 17 and the Android SDK. Builds using the current analytics bundle may require staging the Android-compatible XGBoost Python package and native libraries from a verified local build setup. Confirm the API origin before packaging.

```bash
export JAVA_HOME=/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home
export ANDROID_HOME="$HOME/Library/Android/sdk"

SRIYA_TEST_SHELL=1 PYTHONPATH=src python -B -m unittest discover -s tests -v
flet build apk --arch arm64-v8a armeabi-v7a x86_64 --android-legacy-packaging --output build/android-release

adb="$ANDROID_HOME/platform-tools/adb"
"$adb" devices
"$adb" install -r build/android-release/sriyaapp.apk
"$adb" shell am start -n com.flet.sriyaapp/.MainActivity
```

Verify the APK signature with `apksigner`. An in-place install preserves local reports. The last verified APK is `~/Downloads/SriyaAI-Android11-Workflow-Text.apk`.

See [AGENTS.md](AGENTS.md) for the source map, current project context, and verification steps.
