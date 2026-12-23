#!/usr/bin/env bash
# Build Sell 2 Ship for iOS. Runs on a Mac with Xcode 26 or later.
#
#   ./sell2ship_ios/build_ios.sh simulator                  # .app for the iOS Simulator, no Apple account needed
#   IOS_TEAM_ID=ABCDE12345 ./sell2ship_ios/build_ios.sh ipa  # signed .ipa for registered iPhones
#
# Optional: PYTHON (default python3), BUNDLE_ID (default com.sriyaai.sell2ship),
#           IOS_EXPORT_METHOD (default release-testing, i.e. Ad Hoc)
#
# The app holds no keys or secrets: models, texts and numbers come from the
# Sell-2-Ship server (see MAC_TESTING.md).
set -euo pipefail

TARGET="${1:-simulator}"
APP_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${PYTHON:-python3}"
BUNDLE_ID="${BUNDLE_ID:-com.sriyaai.sell2ship}"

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
  echo "Xcode 26 or later is required (Flet 1.1.4's plugins use the iOS 26 SDK). Found: $(xcodebuild -version | head -1)" >&2
  exit 1
fi
if ! "$PYTHON" -c "import flet, flet_webview" 2>/dev/null; then
  echo "Install the app's packages first: $PYTHON -m pip install flet==1.1.4 flet-webview==1.1.4" >&2
  exit 1
fi

cd "$APP_DIR"
PYTHONPATH=src "$PYTHON" -B -m unittest discover -s tests

COMMON=(
  --yes            # install Flutter and other build tools without asking
  --bundle-id "$BUNDLE_ID"
  --product "Sell 2 Ship"
  --splash-color "#12284B" --splash-dark-color "#12284B"  # as on Android
  --info-plist "ITSAppUsesNonExemptEncryption=false"
)

case "$TARGET" in
  simulator)
    flet build ios-simulator "${COMMON[@]}"
    echo "Built $APP_DIR/build/ios-simulator. Drag the .app onto a running Simulator to install it."
    ;;
  ipa)
    : "${IOS_TEAM_ID:?Set IOS_TEAM_ID to your Apple Developer team ID}"
    flet build ipa "${COMMON[@]}" \
      --ios-team-id "$IOS_TEAM_ID" \
      --ios-export-method "${IOS_EXPORT_METHOD:-release-testing}"
    echo "Built $APP_DIR/build/ipa. Install with Apple Configurator or Xcode (Window > Devices), or upload to TestFlight."
    ;;
  *)
    echo "Usage: $0 [simulator|ipa]" >&2
    exit 2
    ;;
esac
