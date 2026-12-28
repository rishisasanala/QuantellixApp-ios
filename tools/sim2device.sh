#!/bin/bash
# Convert an iOS-simulator .app into an iOS-device (arm64) .app, ad-hoc signed.
# Usage: sim2device.sh /path/to/App.app
set -euo pipefail
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
APP="$1"
MINOS=15.0
SDK=26.2
fail=0

while IFS= read -r f; do
  archs=$(lipo -archs "$f" 2>/dev/null || true)
  [[ " $archs " == *" arm64 "* ]] || { echo "SKIP(no arm64) $f"; continue; }
  if [[ "$archs" != "arm64" ]]; then
    lipo "$f" -thin arm64 -output "$f.tmp" && mv "$f.tmp" "$f"
  fi
  codesign --remove-signature "$f" 2>/dev/null || true
  if ! xcrun vtool -set-build-version ios "$MINOS" "$SDK" -replace -output "$f.tmp" "$f" 2>/tmp/sriya-tools/vtool.err; then
    echo "VTOOL FAIL $f: $(cat /tmp/sriya-tools/vtool.err)"; fail=$((fail+1)); rm -f "$f.tmp"; continue
  fi
  mv "$f.tmp" "$f"
done < <(find "$APP" -type f -print0 | xargs -0 file | grep -E 'Mach-O.*(executable|dynamically linked shared library|bundle)' | grep -v 'for architecture' | sed 's/:.*//' | sort -u)

# Info.plist fixes (main app + embedded frameworks)
find "$APP" -name Info.plist | while read -r p; do
  plutil -replace CFBundleSupportedPlatforms -json '["iPhoneOS"]' "$p" 2>/dev/null || true
  plutil -replace DTPlatformName -string iphoneos "$p" 2>/dev/null || true
  plutil -replace DTSDKName -string "iphoneos$SDK" "$p" 2>/dev/null || true
done

# Ad-hoc sign inside-out: frameworks/dylibs first, then the app.
find "$APP/Frameworks" -depth \( -name '*.framework' -o -name '*.dylib' -o -name '*.so' \) 2>/dev/null | while read -r b; do
  codesign -f -s - --timestamp=none "$b" >/dev/null 2>&1 || echo "SIGN FAIL $b"
done
for d in "$APP"/*.dylib; do codesign -f -s - --timestamp=none "$d" >/dev/null 2>&1 || echo "SIGN FAIL $d"; done
codesign -f -s - --timestamp=none "$APP"
echo "vtool failures: $fail"
