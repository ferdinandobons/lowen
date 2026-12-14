# LowMemInfer for macOS

This experimental SwiftUI launcher opens the bundled CLI in Terminal. It has no resident server or
second inference engine. The developer build includes Python, MLX and their runtime dependencies.
The model is separate. This is a local development image with an ad hoc signature. It has not been
notarized for distribution.

## Build locally

Use an Apple Silicon Mac with macOS 14 or later, Xcode command line tools, a relocatable CPython
3.12 or 3.13 (for example a standalone Python installed by uv), and a project environment containing
the MLX dependencies and `packaging`. Framework-linked Python builds are unsupported. Run from the
repository root with at least 5 GiB free.

```sh
.venv/bin/python -IB macos/test_actions.py
sh macos/build.sh
```

Set `PYTHON` to an absolute path to use a different build environment. The build reads the installed
wheel manifests and the project package configuration. Use a clean, trusted environment. The script
prints a unique output path under `macos/.build/`. It verifies the local signature and disk image.
The image targets the builder's macOS major and minor version because the MLX wheels can have
different OS requirements.

## Use the local build

1. Open the image and drag LowMemInfer into Applications. Eject the image.
2. Select **Set Up Model**. It checks the existing model or asks before downloading about 37 GB
   from Hugging Face. Allow at least 40 GB free for a new model.
3. Select **Check Mac** for the memory plan. Only a `ready` result confirms a usable configuration.
4. Choose **Open Chat**. Offline chat is selected initially. Turn it off to allow automatic web
   searches and public HTTPS page reads. File tools ask for permission.
5. For [coding agents](../docs/USAGE.md), stop chat and choose **Start API Server**.
   It listens on 127.0.0.1, port 8000. Run one model at a time.
6. For an optional [benchmark](../docs/BENCHMARK.md), choose **Benchmark → Run Locally**.
   The separate GitHub action shows a preview and asks before opening the draft.

Use `/exit` in chat or Control-C in the server to stop it. Closing the launcher leaves its Terminal
sessions running. Moving the app to the Trash leaves model files and any manual CLI installation
intact. The launcher makes no changes to shell profiles.

Before public distribution, review third-party licenses, sign the embedded runtime and app with a
Developer ID, notarize the image and test on a clean Mac without a development environment.
