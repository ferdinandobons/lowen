#!/bin/sh
# Local by default. Signing and notarization require separate explicit actions.
set -eu
cd "$(dirname "$0")"
python=${PYTHON:-../.venv/bin/python}
identity=-
case "$#" in
  0) ;;
  2) [ "$1" = --sign ] && [ -n "$2" ] || exit 2
     identity=$2
     security find-identity -v -p codesigning | awk -v id="$identity" '
       /"Developer ID Application:/ && $2 == id {n++} END {exit n!=1}' || {
         echo "Supply a valid Developer ID Application SHA-1 fingerprint." >&2
         exit 1
     } ;;
  *) echo "Usage: sh macos/build.sh [--sign FINGERPRINT]" >&2; exit 2 ;;
esac
pack="${DMGBUILD:-$PWD/.build/pack-tools/bin/dmgbuild}"
[ -x "$pack" ] || { echo "Install the build-only dmgbuild tool as described in macos/README.md." >&2; exit 1; }
[ "$(uname -m)" = arm64 ] || { echo "Apple Silicon required." >&2; exit 1; }
[ "$(df -k . | awk 'END {print $4}')" -ge 5242880 ] || { echo "Allow 5 GiB free before building." >&2; exit 1; }
mkdir -p .build
work=$(mktemp -d "$PWD/.build/package.XXXXXX")
echo "Building in $work"
contents="$work/image/Lowen.app/Contents"
mkdir -p "$contents/MacOS" "$work/AppIcon.iconset"
"$python" -IB check_sources.py --digest > "$work/Source.sha256"
swiftc -parse-as-library -target arm64-apple-macosx14.0 -Osize -module-cache-path "$PWD/.build/SwiftCache" \
    Launcher.swift Tools.swift Models.swift Updates.swift Conversation.swift ChatPane.swift WebText.swift ImageText.swift DocumentText.swift -o "$contents/MacOS/Lowen"
"${PYTHON:-../.venv/bin/python}" -IB package.py "$contents"
swiftc -module-cache-path "$PWD/.build/SwiftCache" Artwork.swift -o "$work/artwork"
"$work/artwork" "$work"
iconutil -c icns "$work/AppIcon.iconset" -o "$contents/Resources/AppIcon.icns"
cp "$work/LowenMenu.png" "$work/LowenMenu@2x.png" "$contents/Resources/"
cp "$work/Source.sha256" "$contents/Resources/"
"$python" -IB check_sources.py "$contents"
"$python" -IB sign_app.py "$work/image/Lowen.app" "$identity"
codesign --verify --strict "$work/image/Lowen.app"
"$pack" -s disk.py -D work="$work" Lowen "$work/Lowen.dmg"
if [ "$identity" != - ]; then
    codesign --timestamp --sign "$identity" --identifier com.ferdinandobons.lowen.dmg "$work/Lowen.dmg"
fi
hdiutil verify -quiet "$work/Lowen.dmg"
sh verify.sh "$work/Lowen.dmg"
(cd "$work" && shasum -a 256 Lowen.dmg > Lowen.dmg.sha256)
if [ "$identity" = - ]; then
    echo "Local test image: $work/Lowen.dmg"
else
    echo "Signed image awaiting notarization: $work/Lowen.dmg"
fi
