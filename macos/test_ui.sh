#!/bin/sh
# Exercise the native chat and local archive without loading a model or contacting a provider.
set -eu
cd "$(dirname "$0")"
mkdir -p .build/ui-tests
testdir="$PWD/.build/ui-tests"
compile() {
    swiftc -parse-as-library -target arm64-apple-macosx14.0 -module-cache-path "$PWD/.build/SwiftCache" "$@"
}
compile -typecheck Launcher.swift Tools.swift Models.swift Updates.swift Conversation.swift ChatPane.swift \
    WebText.swift ImageText.swift DocumentText.swift
swift -module-cache-path "$PWD/.build/SwiftCache" Artwork.swift "$testdir" --menu-bar
swift -module-cache-path "$PWD/.build/SwiftCache" test_menu_bar.swift "$testdir"
for test in activity history web_text; do
    compile Conversation.swift DocumentText.swift ImageText.swift WebText.swift "test_$test.swift" -o "$testdir/$test"
    CFFIXED_USER_HOME=$(mktemp -d "${TMPDIR:-/tmp}/lowen-history.XXXXXXXX")
    export CFFIXED_USER_HOME
    "$testdir/$test" -saveChatHistory NO
    unset CFFIXED_USER_HOME
done
compile Updates.swift test_updates.swift -o "$testdir/updates"
"$testdir/updates"
compile Models.swift test_models.swift -o "$testdir/models"
modelhome=$(mktemp -d "${TMPDIR:-/tmp}/lowen-models.XXXXXXXX")
modelhome=$(cd "$modelhome" && pwd -P)
CFFIXED_USER_HOME="$modelhome" LOWEN_MODEL="$modelhome/Qwen4-35B-A3B-GSQ" "$testdir/models"
