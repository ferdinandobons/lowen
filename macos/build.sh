#!/bin/sh
# Developer image only. No signing identity, external downloads or model files.
set -eu
cd "$(dirname "$0")"
source_dir=${LOWMEMINFER_SOURCE:-..}
[ "$(uname -m)" = arm64 ] || { echo "Apple Silicon required." >&2; exit 1; }
[ "$(df -k . | awk 'END {print $4}')" -ge 5242880 ] || { echo "Allow 5 GiB free before building." >&2; exit 1; }
mkdir -p .build
work=$(mktemp -d "$PWD/.build/package.XXXXXX")
echo "Building in $work"
contents="$work/image/LowMemInfer.app/Contents"
mkdir -p "$contents/MacOS" "$work/AppIcon.iconset"
swiftc -parse-as-library -target arm64-apple-macosx14.0 -Osize -module-cache-path "$PWD/.build/SwiftCache" \
    Launcher.swift -o "$contents/MacOS/LowMemInfer"
"${PYTHON:-../.venv/bin/python}" -IB package.py "$contents"
for edge in 16 32; do
    cp "$source_dir/docs/brand/lowmeminfer/icon-$edge.png" "$work/AppIcon.iconset/icon_${edge}x${edge}.png"
done
cp "$source_dir/docs/brand/lowmeminfer/icon-32.png" "$work/AppIcon.iconset/icon_16x16@2x.png"
iconutil -c icns "$work/AppIcon.iconset" -o "$contents/Resources/AppIcon.icns"
codesign --force --sign - "$work/image/LowMemInfer.app"
codesign --verify --strict "$work/image/LowMemInfer.app"
ln -s /Applications "$work/image/Applications"
hdiutil create -quiet -volname LowMemInfer -fs HFS+ -srcfolder "$work/image" -format UDZO "$work/LowMemInfer.dmg"
hdiutil verify -quiet "$work/LowMemInfer.dmg"
echo "Local test image: $work/LowMemInfer.dmg"
