# Lowen for macOS

[Download Lowen.dmg](https://github.com/ferdinandobons/lowen/releases/latest/download/Lowen.dmg) · [Installation and Terminal setup](../README.md#install-the-mac-app)

This experimental SwiftUI app has a resizable chat window and a Settings panel. It uses the same engine as the CLI. It has no resident server or
second inference engine. The app includes Python, MLX and their runtime dependencies.
The model is separate. A default local build is ad hoc signed. Developer ID signing and Apple notarization are separate distribution steps.

## Build locally

Use an Apple Silicon Mac with macOS 14 or later, Xcode command line tools, a relocatable CPython
3.12 or 3.13 (for example a standalone Python installed by uv), and a project environment containing
the MLX dependencies and `packaging`. Framework-linked Python builds are unsupported. Install the Finder layout tool in its own build environment. Run from the
repository root with at least 5 GiB free.

```sh
.venv/bin/python -m venv macos/.build/pack-tools
macos/.build/pack-tools/bin/python -m pip install dmgbuild==1.6.7
.venv/bin/python -IB macos/test_actions.py
.venv/bin/python -IB macos/test_signing.py
sh macos/test_ui.sh
sh macos/build.sh
```

Before signing, the build keeps only the arm64 slice of universal binaries and strips debug
and local symbols from the bundled runtime. This operates on staged copies. Your Python
installation, development symbols and model files stay untouched.

The layout tool stays on the build Mac. Set `DMGBUILD` to the absolute path of an existing dmgbuild executable to reuse it. Set `PYTHON` to an absolute path to use a different build environment. The build reads the installed
wheel manifests and the project package configuration. Use a clean, trusted environment. The script
prints a unique output path under `macos/.build/`. It renders the app icon at 16 through 1024 pixels, creates a Retina Finder background and verifies the local signature on the mounted read-only image. The build directory contains a layout preview named `layout.png`. Finder draws the real app and Applications link over the background.
The packager reads the minimum macOS versions of all arm64 binaries. For a macOS 14 release, use the macosx_14_0_arm64 wheels of both mlx and mlx-metal. Check LSMinimumSystemVersion in the built Info.plist.

## Use the local build

1. Open the image and drag Lowen into Applications. Eject the image.
2. In **Settings**, choose a Qwen4 GSQ folder and **Verify files**, or choose **Download**. Downloading requires confirmation and at least 40 GB free for about 37 GB from Hugging Face. Resume an interrupted app download from this panel. Only app-managed downloads can be moved to the Trash here.
3. Choose **Check Mac** for the current memory plan or **Test SSD** for disk speed. **Smart Memory** is an optional beta that adjusts the expert cache during chat and API use. The sidebar displays available memory, engine footprint and the latest cache sample.
4. Choose **Open Chat**. Your first message loads the model. You can draft your next message while the model loads or replies. Press Return to send once the arrow returns, or Shift-Return for a new line. Drafts never send automatically. **New chat** clears the conversation while keeping the model loaded.
5. **Settings → Chat tools** lists [web search](../docs/USAGE.md#web-search), file tools and [commands](../docs/USAGE.md#local-commands). Web and file tools start on. Commands require opt-in. Saved choices take precedence. Parallel is the default search service. With the model unloaded, choose Parallel, Bing or DuckDuckGo under **Web search**. Queries go only to the selected service. The model can also open public HTTPS pages directly. The globe is white when web access is on and dark when it is off or paused. Hover to check. Turn it off before sending sensitive text. File actions and commands require approval each time. File reads and commands pause web access until a new chat. Expand **Sources** for up to ten links in light blue. Hover over a link to check its destination.
6. For [coding agents](../docs/USAGE.md), unload chat and choose **Start server** in Settings. Copy the local endpoint for your client. Choose **Stop server** before chatting.
7. For an optional [benchmark](../docs/BENCHMARK.md), choose **Run locally**. Save JSON or preview the report before opening a GitHub issue draft. Nothing is posted automatically.

### Conversations

The sidebar shows the current chat and saved conversations, newest first. **Save on this Mac** starts off. Turn it on to save future exchanges as plain Markdown under `~/Library/Application Support/Lowen/Chats`. Messages and answers can include sensitive text from documents. Drafts, thinking, approval prompts and separate tool logs stay out of the archive. Turning saving off keeps existing files. It cannot recover an earlier unsaved chat.

Use the trash icon beside a conversation to delete it after confirmation. Deleting the current chat clears the model’s conversation and permanently removes its saved copy, if present. Your unsent draft, other conversations and exports stay intact. Wait for a response, import or approval to finish before deleting the current chat.

Choose a saved chat to read or export it. Browsing leaves the open chat alone. **Continue in new chat** puts an editable excerpt of up to 6,000 characters into a new draft for review. Review tool settings and add a question before sending. The model only sees the excerpt you send. Live conversations still have a context limit. Choose an idle timeout in chat options to release memory automatically.

### Memory readings

- **Available on Mac** estimates RAM available across the whole Mac, including reclaimable file cache and excluding swap.
- **Model engine** measures the running model process. **Expert cache** shows the amount used and its current limit. The cache is already included in the engine figure.
- **Smart Memory** is an optional beta. **Enabled** means it is selected. **Active** means the engine is monitoring RAM. It can resize the cache at safe points during a reply. New space fills as experts are requested. More cache may help speed but does not guarantee a faster answer.

Installed capacity uses GiB. Live readings use decimal GB, like the memory planner. [How the cache adjusts](../docs/USAGE.md#adaptive-expert-cache-on-mac-experimental)

### Other settings and attachments

Menu bar controls and automatic GitHub release checks are optional. Turn on **Menu bar** in Settings to show the full-color Lowen logo in the macOS menu bar. Click it for status and controls. Installing an update requires confirmation. Only newer signed and notarized compatible builds are accepted.

The app always uses a dark appearance. Choose **Thinking** next to the globe to set the
effort for the next message. The app remembers your choice, initially **Low**. Changing levels
can cause the next prompt to reread the conversation. Use `/thinking hide` or `/thinking show`
to change visibility separately.

Drop up to five local documents or images together into Chat, press **+**, or use **Command-O**. The app reads UTF-8 TXT,
Markdown, CSV and TSV files, extracts embedded PDF text and uses Apple Vision on images and PDF pages
without text. Review and edit the draft before sending. This works independently of the model's file tools.
The original file stays on your Mac. With web search on, text you send may inform online queries.

Choose **Cancel** to keep your draft and stop reading the selection. You can immediately
add a text file. macOS may take a little longer to stop recognizing text in an image.
The next image or PDF waits for that scan to stop so two scans cannot compete for memory.

Allow up to 25 MB per file, 20 pages per PDF and 6,000 extracted characters per selection including page labels. If one file fails, the draft stays unchanged.
For longer documents, export a page range in Preview or paste an excerpt. Locked PDFs and PDFs that
disallow copying are rejected. If accurate recognition fails, the app retries with fast OCR and marks the extracted text for review. Scans may contain recognition errors. Layout, charts and visual details
are not interpreted. First use may take longer while macOS prepares recognition.

Use **End Chat & Unload** before changing local permissions. Closing the window ends the session. Setup, checks, benchmarks and the server run inside the app. Moving the app to the Trash leaves models, saved chats and any manual CLI installation intact.

Before public distribution, review third-party licenses, sign the embedded runtime and app with a
Developer ID, notarize the image and test on a clean Mac without a development environment.

### Release preflight

The bundle excludes development headers, test data and unused training code. The local build copies the mounted app to a temporary path with spaces. It runs the custom Metal kernel self-test after signing and checks chat template rendering, the CLI,
server help, download helper and missing-model chat response with an empty home and system PATH.
This does not test a different Mac. Review the bundled versions in
`Contents/Resources/engine/RUNTIME.txt` alongside the license files and
`Contents/Resources/THIRD_PARTY.txt`. Review supplemental notices when updating dependencies.

Run `sh macos/check_distribution.sh /absolute/path/to/Lowen.dmg` on the **final** signed,
notarized and stapled image. It verifies the same Developer ID team across the disk image,
launcher and every embedded native binary, checks secure timestamps on all signatures,
checks hardened runtime on the app and embedded
code, and runs Gatekeeper assessments. A developer image must fail this check. Use the SHA-256 printed after
success for the release, since signing and stapling change the local build checksum.

### Signing a release candidate

Build from the same reviewed checkout and version as the CLI. Rebuild after every engine or
launcher change. The mounted image is checked against the engine file list, file contents,
app version and a digest of build inputs. A version match alone is insufficient.

1. In Xcode, use the Account Holder's team to create a Developer ID Application certificate
   if needed. Keep its private key in Keychain. Store any password-protected recovery export
   outside the checkout. Never put signing keys or passwords in a build command.
2. Run `security find-identity -v -p codesigning` locally. Pass the selected Developer ID
   Application fingerprint to `sh macos/build.sh --sign FINGERPRINT`. The build signs the
   embedded native runtime first, then the app and then the DMG. Omitting both arguments
   creates an ad hoc local test build.
3. After reviewing the signed image, use a previously configured notarytool Keychain profile.
   `sh macos/notarize.sh /absolute/path/to/Lowen.dmg PROFILE` sends the DMG to Apple,
   requires an exact checksum for `Lowen.dmg` before submission, waits for an explicit
   `Accepted` response and checks that the image has not changed.
   Only then does it staple the ticket and run the final checks. It does not publish to GitHub.
4. Run the final preflight again from the release checkout immediately before attaching the image
   and its updated checksum to a release. A changed input requires a new build and notarization.
