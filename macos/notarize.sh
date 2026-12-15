#!/bin/sh
# Explicitly submit a freshly signed DMG using a preconfigured Keychain profile.
set -eu
[ "$#" = 2 ] && [ -n "$2" ] || {
    echo 'Usage: sh macos/notarize.sh /absolute/path/to/Lowen.dmg KEYCHAIN_PROFILE' >&2
    exit 2
}
case "$1" in /*/Lowen.dmg) ;; *) exit 2 ;; esac
image=$1
cd "$(dirname "$0")"
original=$(cd "$(dirname "$image")" && shasum -a 256 Lowen.dmg)
printf '%s\n' "$original" | cmp -s - "$image.sha256" || {
    echo "Missing or incorrect Lowen.dmg checksum. Refusing submission." >&2
    exit 1
}
unchanged() {
    [ "$original" = "$(cd "$(dirname "$image")" && shasum -a 256 Lowen.dmg)" ] || {
        echo "The image changed during verification. Stopping." >&2
        exit 1
    }
}
sh check_distribution.sh "$image" --before-submission
unchanged
reply=$(xcrun notarytool submit "$image" --keychain-profile "$2" --wait --output-format json) || {
    printf '%s\n' "$reply" >&2
    exit 1
}
printf '%s\n' "$reply"
decision=$(printf '%s\n' "$reply" | plutil -extract status raw -)
[ "$decision" = Accepted ] || {
    echo "Apple did not accept the image. Review the submission before retrying." >&2
    exit 1
}
unchanged
xcrun stapler staple "$image"
sh check_distribution.sh "$image"
(cd "$(dirname "$image")" && shasum -a 256 Lowen.dmg > Lowen.dmg.sha256)
