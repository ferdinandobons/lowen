#!/bin/sh
# Each .command is a fixed action. Never evaluate text from a path or a model.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/engine" && pwd)
cd "$HOME"
bin="$root/.venv/bin"
export LOWMEMINFER_LAUNCHER=1 HF_HUB_DISABLE_TELEMETRY=1
export SSL_CERT_FILE="$("$bin/python" -IB -m certifi)"
model=${LOWMEMINFER_MODEL:-"$HOME/models/Qwen4-35B-A3B-GSQ"}
case "${0##*/}" in
  Setup.command) exec "$bin/python" -IB "$root/scripts/setup_model.py" ;;
  Chat.command) exec "$bin/lowmeminfer" --model "$model" ;;
  Offline.command) exec "$bin/lowmeminfer" --model "$model" --offline ;;
  Serve.command) exec "$bin/lowmeminfer" serve --model "$model" --host 127.0.0.1 ;;
  Check.command) exec "$bin/lowmeminfer" doctor --model "$model" ;;
  Benchmark.command) exec "$bin/lowmeminfer" benchmark --model "$model" ;;
  Share.command) exec "$bin/lowmeminfer" benchmark --model "$model" --share ;;
  *) exit 2 ;;
esac
