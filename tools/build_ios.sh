#!/usr/bin/env bash
# Build the SriyaAi iOS app from the same sources as the Android APK.
# Runs on macOS only (Apple requires Xcode to build iOS apps).
#
#   ./tools/build_ios.sh simulator                  # .app for the iOS Simulator, no Apple account needed
#   IOS_TEAM_ID=ABCDE12345 ./tools/build_ios.sh ipa  # signed .ipa for registered test iPhones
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

# A provider key inside the app bundle can be extracted by anyone who has the
# .ipa. Testers enter the key in the app (Agent connection) instead.
if [[ -f "$ROOT/src/assets/provider-key.txt" && "${ALLOW_BUNDLED_KEY:-0}" != "1" ]]; then
  echo "src/assets/provider-key.txt would be shipped inside the app. Remove it, or set ALLOW_BUNDLED_KEY=1." >&2
  exit 1
fi

cd "$ROOT"
if [[ -d "$SHELL_DIR" ]]; then
  "$PYTHON" tools/bundle_shell.py "$SHELL_DIR"
else
  echo "Note: $SHELL_DIR not found, using the checked-in src/shell_runtime." >&2
fi
SRIYA_TEST_SHELL=1 PYTHONPATH=src "$PYTHON" -B -m unittest discover -s tests

COMMON=(
  --yes            # install Flutter and other build tools without asking
  --module-name main_ios
  --bundle-id "$BUNDLE_ID"
  --product SriyaAi
  --splash-color "#F3F6FB"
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
  *)
    echo "Usage: $0 [simulator|ipa]" >&2
    exit 2
    ;;
esac
