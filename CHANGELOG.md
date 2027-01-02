# Changelog

## Unreleased

- Qwen4 GSQ checks the same startup minimum on every supported Mac. Allow 3.47 GB available with automatic settings, including 500 MB of headroom. Larger fixed settings can raise the minimum. `lowen doctor --model PATH` reports how much RAM to free if needed.
- The source installer checks configuration and tokenizer files before fetching model weights. It retries missing or damaged files once. This fixes a case where `hf` silently omitted all JSON files ([#1](https://github.com/ferdinandobons/lowen/issues/1)).
- `lowen serve -v` prints `[prefill]` and `[generation]` rates to stderr, with cached tokens counted separately. Use `-q` to suppress the progress lines.
- GSQ startup checks the actual slot sizes against the cache budget before issuing expert reads.

## [v0.5.1](https://github.com/ferdinandobons/lowen/releases/tag/v0.5.1) · 2026-12-21

### Faster model preparation on Apple Silicon

- Lowen now uses Metal automatically to prepare large Q5_K weights. The app and CLI keep the original weight bits, use CPU packing for small matrices and reuse existing model files.
- The loader limits temporary memory and avoids an extra copy of the output layer when MLX supports shared memory. On the 500 MB expert cache plan, Lowen can free slots earlier while reading a prompt. The context and expert selection stay unchanged.
- Turn on **Menu bar** in Settings to see the full-color Lowen logo and access status and controls.

On one 8 GB M2 Air, model preparation averaged **3.65 s with Metal and 4.94 s with tiled CPU packing** in the same build (26.1% less time). Four sessions used a 500 MB expert cache. All eight short replies and 24 vocabulary score vectors matched their references. Peak memory averaged 6.8 MiB higher and the follow-up started about 0.05 s later with Metal. This test measures one stage of startup. It does not establish a change in sustained tokens per second. [Method and measurements](https://github.com/ferdinandobons/lowen/blob/v0.5.1/docs/ENGINEERING.md#model-preparation-on-apple-silicon).

### Install or update

[Download Lowen.dmg](https://github.com/ferdinandobons/lowen/releases/download/v0.5.1/Lowen.dmg) · [SHA-256 checksum](https://github.com/ferdinandobons/lowen/releases/download/v0.5.1/Lowen.dmg.sha256)

The signed, notarized app requires Apple Silicon and macOS 14 or later. Tested on macOS 27. Check for updates in Settings, or quit Lowen and drag the app from the DMG into Applications. Your existing model and saved chats stay in place. The optional Qwen4 download takes about 37 GB. [Setup and Terminal access](https://github.com/ferdinandobons/lowen/tree/v0.5.1#install-the-mac-app).

## [v0.5.0](https://github.com/ferdinandobons/lowen/releases/tag/v0.5.0) · 2026-12-15

### Lowen for Mac

- Install the signed, notarized Mac app from [Lowen.dmg](https://github.com/ferdinandobons/lowen/releases/download/v0.5.0/Lowen.dmg). Apple Silicon and macOS 14+ are required. Tested on macOS 27. The Qwen4 model is separate and needs about 37 GB on disk.
- Open the DMG, drag Lowen to Applications and choose an existing model or approve the download in Settings. The [quick start](https://github.com/ferdinandobons/lowen#install-the-mac-app) includes Terminal access to the same runtime.
- Use the same default thinking level, tools and prompt in both interfaces. Local commands require opt-in and approval. Terminal chat recognizes the app’s selected or downloaded model. Use `--no-web`, `--no-files` or `--offline` to limit tools.
- Check for updates in Settings. Lowen verifies the Developer ID, notarization, version and operating system requirement before installing.


- Start the CLI and desktop helper without loading the local HTTP server. The server loads when you run `serve`.
- Reduce the installed Mac app size, check model files once at launch and cut repeated work while typing or displaying sources.
- Cancel text recognition on images and scanned PDFs. You can import a text file while macOS finishes stopping a scan.
- Draft the next message in the Mac app while the model loads or replies. Send it when the response finishes. The new chat screen keeps just the logo and greeting above the composer, with a rounded Thinking menu next to the globe.
- Use Parallel for web searches by default. Choose Bing or DuckDuckGo in Settings or with `--search-provider`. Only the selected provider receives search queries. Free usage limits apply.
- Screen more links, show up to ten sources and select relevant passages from longer pages. Revisit excerpts locally when the model asks to search again.
- Refresh only the streaming chat line, keep turn errors visible and recognize web addresses in inline code.
- Use a white globe for active web access and a dark globe when off or paused. Delete individual conversations from the sidebar after confirmation.

- Use the new memory module logo in the README, website, social preview and iTerm2 startup banner.

- Register interactive chat tools with Qwen's native template. Filter unrelated Bing results and handle balanced parentheses, fragments and bounded gzip pages when reading links.
- Report DNS, TLS and connection failures separately. Use certifi when Python has no loaded root certificates and no explicit CA override.

- The package, Python imports and terminal command now use `lowen`. Run `sh scripts/install.sh` from the updated checkout and open a new Terminal window. Existing model files can be reused.
- Use `LOWEN_MODEL` for custom model locations. The local settings directory is `~/.lowen`.

## [v0.4.0](https://github.com/ferdinandobons/lowen/releases/tag/v0.4.0) · 2026-12-13 · Pre-release

### Optional SSD prefetch history on Apple Silicon

Use `lowen --prefetch-history` to try a more selective SSD read policy with Qwen4 GSQ. Lowen tracks repeated misses during generation and defers unlikely reads until the model asks for them. Every selected expert still runs. This experimental option is off by default.

- Use `lowen doctor --prefetch-history` to check the effective setting. The flags also work with `run` and `serve`.
- Use `--no-prefetch-history` to override `PT_PREFETCH_HISTORY=1`. The option requires GSQ and single-token decoding.
- Switching the option preserves compatible saved prompts. No model conversion or new download is needed.

#### Verification

On an 8 GB M2 MacBook Air, two replies matched all 94 reference tokens and full score digests. The second turn reused 92 tokens. The policy deferred 592 speculative reads and later served 58 of those on demand. This is a scheduling count. Actual SSD traffic and speed depend on the workload. The Apple Silicon test selection passed 328 tests with three skips.

#### Update

From a clean checkout on main, run the following commands.

```sh
git pull --ff-only
sh scripts/install.sh
```

Open a new Terminal window and run `lowen doctor`. See the [quick start](https://github.com/ferdinandobons/lowen/blob/v0.4.0/README.md#quick-start) and [engine options](https://github.com/ferdinandobons/lowen/blob/v0.4.0/docs/USAGE.md).

## [v0.3.1](https://github.com/ferdinandobons/lowen/releases/tag/v0.3.1) · 2026-12-12 · Pre-release

### Safer expert streaming and clearer memory checks

- Pending SSD reads keep their destination buffers alive, including when a multi-part read fails during submission.
- Interrupted recycling no longer queues the same buffer twice on retry. Eviction waits for outstanding GPU work and keeps the cache size consistent.
- Invalid expert frequency profiles are ignored during startup.
- On larger Apple Silicon Macs, chat and `lowen doctor` warn when the full-context GSQ estimate exceeds available memory. Manual budgets now account for expert slot alignment. See the [16 GB Mac guide](https://github.com/ferdinandobons/lowen/blob/v0.3.1/docs/MAC_QUICKSTART.md#can-i-use-a-16-gb-apple-silicon-mac).

#### Update

From a clean checkout on main, run the following commands. Existing model files are reused.

```sh
git pull --ff-only
sh scripts/install.sh
```

Open a new Terminal window and run `lowen doctor`. For a new installation, follow the [quick start](https://github.com/ferdinandobons/lowen/blob/v0.3.1/README.md#quick-start).

#### Validation

On an 8 GB M2 MacBook Air, a two-turn English and Italian check matched all 94 generated tokens and the full score digests against the reference. The second turn reused 92 tokens. The Mac test selection passed 325 tests with three skips. The CUDA backend was not tested. Larger Mac memory plans were tested with simulated configurations.

This patch keeps the default cache policy and model quantization unchanged. Experimental throughput changes are excluded.

## [v0.3.0](https://github.com/ferdinandobons/lowen/releases/tag/v0.3.0) · 2026-12-12 · Pre-release

### Guided setup on Apple Silicon

You can now run `lowen` from any folder in a new Terminal window. The installer keeps Python dependencies inside the project and adds the Lowen command directory to your zsh or Bash profile. Keep the project folder in place.

#### Install or update

On an Apple Silicon Mac with Git and Python 3.12+, follow the [manual steps or copy the AI setup prompt](https://github.com/ferdinandobons/lowen/blob/v0.3.0/README.md#1-install-lowen).

To update a clean checkout on main, run these commands inside the project folder.

```sh
git pull --ff-only
sh scripts/install.sh
```

The installer reuses existing model files. For a new download, allow 40 GB of free space. After confirmation, setup fetches the Qwen4-35B-A3B weights, Q8_0 n-gram table and tokenizer from ISTA-DASLab on Hugging Face (about 37 GB). The source archives do not include the model. To resume an interrupted download, run `sh scripts/install.sh model`.

Open a new Terminal window and run `lowen doctor` to check readiness. Start with `lowen` or use `lowen --offline` to disable web and file tools.

This pre-release changes installation and download handling. Model quantization and inference behavior are unchanged.

## [v0.2.0](https://github.com/ferdinandobons/lowen/releases/tag/v0.2.0) · 2026-12-12 · Pre-release

### Faster startup on an 8 GB Mac

In four alternating offline terminal runs on one MacBook Air M2, the input prompt appeared in **13.1 seconds** on average with the new GGUF loader, down from **24.6 seconds** with the preceding loader. Both used the same Qwen4-35B-A3B GSQ files. Lowen skips unused tokenizer metadata on gguf 0.19.0 and packs dense 4-bit and 8-bit values directly. The published quantization and expert selection stay unchanged.

This measures startup. Long prompts still take time, and system swap activity varied and was higher in aggregate on the optimized runs. Results on other Macs may differ.

### Changes since v0.1.0

- Start a conversation with `lowen`. This replaces `lowen chat`. The dashboard and `monitor` command have been removed.
- Interactive GSQ chat can search the web and open public HTTPS pages automatically. **Use `lowen --offline` for private prompts.** Local file actions require approval.
- Thinking defaults to low. See reasoning and answers as they stream, with formatted Markdown, links and per-turn statistics.
- The Mac CLI checks for an existing chat before loading another model and watches for terminal disconnects.
- The local API server accepts larger bursts of incoming connections while keeping generation serialized.

### Install or upgrade

Follow the [Mac quick start](https://github.com/ferdinandobons/lowen/blob/v0.2.0/docs/MAC_QUICKSTART.md). For an existing clean checkout on main, exit chat, run `git pull --ff-only`, then `sh scripts/install.sh` and `source .venv/bin/activate`. Run `lowen --version` to verify the update. You can reuse the existing model files. The source archives do not include weights.

## [v0.1.0](https://github.com/ferdinandobons/lowen/releases/tag/v0.1.0) · 2026-12-11 · Pre-release

Initial Apple Silicon release with Qwen4-35B streaming, terminal chat, a local API server and the original dashboard.
