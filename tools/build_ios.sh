#!/usr/bin/env bash
# Build the SriyaAi iOS app from the same sources as the Android APK.
# Runs on macOS only (Apple requires Xcode to build iOS apps).
#
#   ./tools/build_ios.sh simulator                  # .app for the iOS Simulator, no Apple account needed
#   IOS_TEAM_ID=ABCDE12345 ./tools/build_ios.sh ipa  # signed .ipa for registered test iPhones
#   ./tools/build_ios.sh ipa-unsigned               # unsigned .ipa for a real iPhone, to be signed
#                                                   # by a sideloading tool (e.g. Sideloadly) with a
#                                                   # free Apple ID; no paid Apple account needed
#
# Optional: SHELL_DIR (default ../shell_v1_3; the checked-in src/shell_runtime is used if absent),
#           BUNDLE_ID (default com.sriyaai.app), PYTHON (default python3),
#           IOS_EXPORT_METHOD (default release-testing, i.e. Ad Hoc)
set -euo pipefail

TARGET="${1:-simulator}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SHELL_DIR="${SHELL_DIR:-$ROOT/../shell_v1_3}"
BUNDLE_ID="${BUNDLE_ID:-com.sriyaai.app}"
PYTHON="${PYTHON:-python3}"

if [[ "$(uname)" != "Darwin" ]]; then
  echo "iOS builds need macOS with Xcode. Run this script on a Mac." >&2
  exit 1
fi
if ! xcodebuild -version >/dev/null 2>&1; then
  echo "Xcode is missing. Install it from the App Store, then run: sudo xcode-select -s /Applications/Xcode.app" >&2
  exit 1
fi
XCODE_MAJOR="$(xcodebuild -version | head -1 | awk '{print $2}' | cut -d. -f1)"
if (( XCODE_MAJOR < 26 )); then
  echo "Xcode 26 or later is required (the app's plugins use the iOS 26 SDK). Found: $(xcodebuild -version | head -1)" >&2
  exit 1
fi

# Demo build: SRIYA_DEMO_KEY="sk-..." builds the key into the app, so the agent
# runs in the background (there is no key screen, as on Android). The key file exists
# only during the build (it is git-ignored) and is deleted afterwards.
# Anyone who has the built app can extract the key. Use a separate key with a
# spending limit, keep the build private, and revoke the key after the demo.
KEY_FILE="$ROOT/src/assets/provider-key.txt"
CLEANUP=":"
if [[ -n "${SRIYA_DEMO_KEY:-}" ]]; then
  if [[ -f "$KEY_FILE" ]]; then
    echo "$KEY_FILE already exists. Remove it before a demo build." >&2
    exit 1
  fi
  echo "Demo build: the provider key is built into the app." >&2
  CLEANUP='rm -f "$KEY_FILE"'
  trap "$CLEANUP" EXIT
  ( umask 077; printf '%s' "$SRIYA_DEMO_KEY" > "$KEY_FILE" )
elif [[ -f "$KEY_FILE" && "${ALLOW_BUNDLED_KEY:-0}" != "1" ]]; then
  echo "$KEY_FILE would be shipped inside the app. Remove it, use SRIYA_DEMO_KEY, or set ALLOW_BUNDLED_KEY=1." >&2
  exit 1
fi

cd "$ROOT"
if [[ -d "$SHELL_DIR" ]]; then
  "$PYTHON" tools/bundle_shell.py "$SHELL_DIR"
else
  echo "Note: $SHELL_DIR not found, using the checked-in src/shell_runtime." >&2
fi
SRIYA_TEST_SHELL=1 PYTHONPATH=src "$PYTHON" -B -m unittest discover -s tests

# XGBoost, as on Android (tools/package_android_xgboost.py). Without it the engine
# uses scikit-learn's GradientBoosting and the Decision Tree driver weights differ
# from Android. Built once for the iOS Simulator, then reused (XGBOOST_IOS_DIR).
# A real-iPhone build (ipa) cannot load a library from the app's data folder, so
# it keeps the fallback. Set SKIP_XGBOOST=1 to build without it.
XGB_VERSION=3.1.2
# Universal (Apple chip + Intel), so the Decision Tree matches Android on any Mac.
XGB_DIR="${XGBOOST_IOS_DIR:-$ROOT/.cache/xgboost-ios-$XGB_VERSION-universal}"
if [[ "$TARGET" == simulator && "${SKIP_XGBOOST:-0}" != 1 ]]; then
  if [[ -e "$ROOT/src/xgboost" ]]; then
    echo "$ROOT/src/xgboost exists (an Android XGBoost staging?). Remove it before an iOS build." >&2
    exit 1
  fi
  build_xgboost() {
    command -v cmake >/dev/null || { echo "cmake is missing (brew install cmake)." >&2; return 1; }
    echo "Building XGBoost $XGB_VERSION for the iOS Simulator (arm64 + x86_64). This takes a few minutes once." >&2
    rm -rf "$XGB_DIR" &&
    git clone --quiet --depth 1 --branch "v$XGB_VERSION" --recurse-submodules --shallow-submodules \
      https://github.com/dmlc/xgboost.git "$XGB_DIR" &&
    cmake -S "$XGB_DIR" -B "$XGB_DIR/build-ios" -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphonesimulator \
      -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64" -DCMAKE_OSX_DEPLOYMENT_TARGET=13.0 \
      -DUSE_OPENMP=OFF &&
    cmake --build "$XGB_DIR/build-ios" --target xgboost -j "$(sysctl -n hw.ncpu)" &&
    test -f "$XGB_DIR/lib/libxgboost.dylib"
  }
  if [[ -f "$XGB_DIR/lib/libxgboost.dylib" ]] || build_xgboost; then
    file "$XGB_DIR/lib/libxgboost.dylib" >&2 || true
    # Staged only for flet build, then removed (src/xgboost is git-ignored).
    trap "$CLEANUP; rm -rf \"\$ROOT/src/xgboost\"" EXIT
    "$PYTHON" tools/package_ios_xgboost.py "$XGB_DIR" || {
      rm -rf "$ROOT/src/xgboost"
      echo "WARNING: XGBoost could not be staged; this app uses GradientBoosting." >&2
    }
  else
    # The app still works; the engine uses GradientBoosting, as before.
    rm -rf "$XGB_DIR"
    echo "WARNING: XGBoost could not be built; this app uses GradientBoosting, so its Decision Tree weights differ from Android." >&2
  fi
fi

COMMON=(
  --yes            # install Flutter and other build tools without asking
  --module-name main_ios
  --bundle-id "$BUNDLE_ID"
  --product SriyaAI
  --splash-color "#12284B" --splash-dark-color "#12284B"  # as Android: the app icon on dark blue
  --info-plist "ITSAppUsesNonExemptEncryption=false" "UIFileSharingEnabled=true" "LSSupportsOpeningDocumentsInPlace=true"
)

case "$TARGET" in
  simulator)
    flet build ios-simulator "${COMMON[@]}"
    echo "Built build/ios-simulator. Drag the .app onto a running Simulator to install it."
    ;;
  ipa)
    : "${IOS_TEAM_ID:?Set IOS_TEAM_ID to your Apple Developer team ID}"
    flet build ipa "${COMMON[@]}" \
      --ios-team-id "$IOS_TEAM_ID" \
      --ios-export-method "${IOS_EXPORT_METHOD:-release-testing}"
    echo "Built build/ipa. Install with Apple Configurator or Xcode (Window > Devices), or upload to TestFlight."
    ;;
  ipa-unsigned)
    # Without a provisioning profile Flet runs "flutter build ipa --no-codesign", which
    # leaves an Xcode archive. Its .app, put in a Payload folder and zipped, is an unsigned
    # .ipa; a sideloading tool signs it with the tester's Apple ID when it installs it.
    rm -rf build/ipa build/SriyaAi-unsigned.ipa
    flet build ipa "${COMMON[@]}"
    APP="$(find build/ipa -maxdepth 5 -type d -path '*.xcarchive/Products/Applications/*.app' | head -1)"
    if [[ -z "$APP" ]]; then
      echo "No .app found in the Xcode archive:" >&2
      find build/ipa -maxdepth 4 >&2 || true
      exit 1
    fi
    if find "$APP" -name provider-key.txt | grep -q .; then
      echo "The app contains provider-key.txt. Unsigned test builds must not ship a key." >&2
      exit 1
    fi
    STAGE="$(mktemp -d)"
    mkdir "$STAGE/Payload"
    ditto "$APP" "$STAGE/Payload/$(basename "$APP")"
    ( cd "$STAGE" && zip -qry -X "$ROOT/build/SriyaAi-unsigned.ipa" Payload )
    rm -rf "$STAGE"
    echo "Built build/SriyaAi-unsigned.ipa ($(basename "$APP")). Install it with Sideloadly or a similar tool."
    ;;
  *)
    echo "Usage: $0 [simulator|ipa|ipa-unsigned]" >&2
    exit 2
    ;;
esac
