#!/bin/sh
# Read-only public release preflight. Never sign, submit, install or publish.
set -eu
image=${1:?Pass the path to the final Lowen.dmg}
test -f "$image"
mode=${2:-final}
case "$mode" in final|--before-submission) ;; *) exit 2 ;; esac
hdiutil verify -quiet "$image"
check_identity() {
    info=$(codesign --display --verbose=4 "$1" 2>&1) || {
        echo "Distribution blocked. Missing signature on $1" >&2
        exit 1
    }
    printf '%s\n' "$info" | grep -q '^Authority=Developer ID Application:' || {
        echo "Distribution blocked. A Developer ID Application signature is required on $1" >&2
        exit 1
    }
    codesign --verify --strict --verbose=2 "$1"
}
check_identity "$image"
if [ "$mode" = final ]; then
    xcrun stapler validate "$image"
    spctl --assess --type open --context context:primary-signature "$image"
fi
mount_dir=$(mktemp -d)
hdiutil attach -quiet -readonly -nobrowse -mountpoint "$mount_dir" "$image"
trap 'hdiutil detach -quiet "$mount_dir"' EXIT
app="$mount_dir/Lowen.app"
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
"${PYTHON:-$here/../.venv/bin/python}" -IB "$here/check_sources.py" "$app/Contents"
"${PYTHON:-$here/../.venv/bin/python}" -IB "$here/check_signatures.py" "$image" "$app"
codesign --verify --deep --strict "$app"
if [ "$mode" = final ]; then
    spctl --assess --type execute "$app"
    shasum -a 256 "$image"
else
    echo "Pre-submission only. Not yet cleared for distribution."
fi
