#!/bin/sh
# Check the actual read-only volume after Finder metadata has been written.
set -eu
image=$1
mount_dir=$(mktemp -d "$(dirname "$image")/verify.XXXXXX")
hdiutil attach -quiet -readonly -nobrowse -mountpoint "$mount_dir" "$image"
trap 'hdiutil detach -quiet "$mount_dir"' EXIT
app="$mount_dir/Lowen.app"
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
"${PYTHON:-$here/../.venv/bin/python}" -IB "$here/check_sources.py" "$app/Contents"
codesign --verify --strict "$app"
swift -module-cache-path "$here/.build/SwiftCache" "$here/test_menu_bar.swift" "$app/Contents/Resources"
[ "$(readlink "$mount_dir/Applications")" = /Applications ]
[ -s "$mount_dir/.background.tiff" ]
[ -s "$mount_dir/.DS_Store" ]
[ -s "$mount_dir/.VolumeIcon.icns" ]
"$app/Contents/Resources/engine/.venv/bin/lowen" --version
"$app/Contents/Resources/engine/.venv/bin/lowen" benchmark --help > /dev/null
# Test a drag-installed copy without a developer PATH, project or user model.
scratch=$(mktemp -d "$(dirname "$image")/clean.XXXXXX")
mkdir "$scratch/Clean Home" "$scratch/Test Applications"
installed="$scratch/Test Applications/Lowen.app"
ditto "$app" "$installed"
codesign --verify --strict "$installed"
engine="$installed/Contents/Resources/engine"
test -s "$engine/RUNTIME.txt"
(
    cd "$scratch/Clean Home"
    clean() { env -i HOME="$PWD" PATH=/usr/bin:/bin HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 "$@"; }
    bin="$engine/.venv/bin"
    # Exercise the trimmed runtime in a clean home, including the actual custom Metal kernel.
    clean "$bin/python" -IB - <<'PY'
import mlx.core as mx
from mlx_lm.utils import load_model
from transformers import AutoTokenizer
from transformers.utils.chat_template_utils import render_jinja_template
from lowen import live_memory, mlx_qwen4, gguf_dense, gguf_kernels, gguf_q5
assert mx.sum(mx.arange(5)).item() == 10
gguf_kernels.selftest()
# Check the actual default dispatch inside the clean drag-installed copy.
import numpy as np
from unittest.mock import patch
raw = np.random.default_rng(35873).integers(256, size=(64, 8 * 176), dtype=np.uint8)
with patch.object(gguf_q5, "compact", wraps=gguf_q5.compact) as convert:
    linear = gguf_dense._linear_from(None, raw, "Q5_K")
    convert.assert_called_once()
for key, expected in zip(("weight", "scales", "biases", "sc", "m"),
                         gguf_dense._pack5_tiled(raw, 2048), strict=True):
    assert np.asarray(getattr(linear, key)).tobytes() == expected.tobytes()
print("Verified default Q5_K Metal dispatch and identical packed weights")
rendered, _ = render_jinja_template(conversations=[[dict(role="user", content="Hello")]],
                                    chat_template="{{ messages[0].content }}")
assert rendered == ["Hello"]
PY
    clean "$bin/lowen" --help >/dev/null
    clean "$bin/lowen" serve --help >/dev/null
    clean "$bin/hf" --help >/dev/null
    status=0
    clean "$bin/python" -IB -m lowen.desktop --web </dev/null >bridge.json || status=$?
    test "$status" -eq 1
    clean "$bin/python" -IB -c 'import json; msg=json.load(open("bridge.json")); assert msg["type"]=="error" and "Set Up Model" in msg["text"]'
)
# Inspect Finder metadata using the same build tools, never the bundled Python.
tools=${DMGBUILD:-"$PWD/.build/pack-tools/bin/dmgbuild"}
"$(dirname "$tools")/python" - "$mount_dir" <<'PY'
from ds_store import DSStore
from pathlib import Path
import sys
with DSStore.open(str(Path(sys.argv[1]) / ".DS_Store"), "r") as store:
    settings = store["."]["icvp"]
    assert settings["backgroundType"] == 2 and settings.get("backgroundImageAlias")
    assert settings["iconSize"] == 112
    assert store["."]["bwsp"]["WindowBounds"].endswith("{660, 386}}")
    assert store["Lowen.app"]["Iloc"] == (158, 207)
    assert store["Applications"]["Iloc"] == (502, 207)
PY
# Verify both Finder caption areas in the actual background at every stored scale.
swift -module-cache-path "$here/.build/SwiftCache" - "$mount_dir/.background.tiff" <<'SWIFT'
import AppKit
let images = NSBitmapImageRep.imageReps(withContentsOfFile: CommandLine.arguments[1])!.compactMap { $0 as? NSBitmapImageRep }
precondition(!images.isEmpty)
for bitmap in images {
    precondition(bitmap.colorSpace == .sRGB && bitmap.bitsPerSample == 8 && bitmap.samplesPerPixel == 4)
    let scale = bitmap.pixelsWide / 660
    precondition(scale >= 1 && bitmap.pixelsHigh == 386 * scale)
    for center in [158, 502] {
        for x in [center - 64, center, center + 64] {
            for y in [275, 283, 291] {
                // colorAt returns calibrated RGB even for sRGB TIFFs. Inspect the encoded samples.
                var pixel = [Int](repeating:0,count:4)
                bitmap.getPixel(&pixel,atX:x * scale,y:y * scale)
                precondition(pixel[3] == 255)
                for channel in pixel.prefix(3) {
                    let luminance = pow((Double(channel) / 255 + 0.055) / 1.055, 2.4)
                    precondition((luminance + 0.05) / 0.05 >= 4.5 && 1.05 / (luminance + 0.05) >= 4.5,
                                 "Finder caption contrast failed")
                }
            }
        }
    }
    print("Finder captions verified at \(scale)x")
}
SWIFT
