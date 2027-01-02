<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/lowen/lowen-dark.svg">
    <img src="docs/brand/lowen/lowen-light.svg" alt="Lowen — local inference for Macs with limited RAM" width="275">
  </picture>
</p>

<h3 align="center">Run large language models on Macs with limited RAM.</h3>

<p align="center">Open-source local inference for Apple Silicon. Tested with Qwen4-35B on an 8 GB M2 MacBook Air.</p>

<p align="center">
  <a href="https://github.com/ferdinandobons/lowen/releases/latest/download/Lowen.dmg"><strong>Download Lowen for Mac ↓</strong></a> ·
  <a href="https://github.com/ferdinandobons/lowen/releases/tag/v0.5.1">Latest release · v0.5.1</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#results-in-detail">Benchmarks</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="docs/POSITIONING.md">Who it’s for</a> ·
  <a href="docs/BENCHMARK.md">Check your Mac</a>
</p>

| Test machine | RAM during generation | Decode speed | MMLU (1,000 questions) |
|---|---|---|---|
| MacBook Air M2, 8 GB | About 4 GB | 5.3 tokens/s | 79.4% |

> **Experimental.** We measured decode speed on a fixed code sequence with other apps closed. Chat speed varies with the prompt and available memory. See [M2 Air measurements and limitations](#results-in-detail) and [M4 Pro community benchmarks](#community-benchmarks).

## Install the Mac app

1. [Download Lowen.dmg](https://github.com/ferdinandobons/lowen/releases/latest/download/Lowen.dmg) for **Apple Silicon, macOS 14 or later**. The app includes Python and MLX.
2. Open the disk image, drag **Lowen** to **Applications**, eject the image and open Lowen.
3. In Settings, choose an existing Qwen4 GSQ folder or approve the separate model download (about 37 GB, 40 GB free required). Choose **Open Chat** and type a message.

Lowen is Developer ID signed and notarized by Apple. [Verify the download](https://github.com/ferdinandobons/lowen/releases/latest/download/Lowen.dmg.sha256) with `shasum -a 256 ~/Downloads/Lowen.dmg`. Tested on an M2 Air running macOS 27. The deployment target is macOS 14. We have yet to test macOS 14–26 on hardware.

To use the **same installed engine** in Terminal, run this in the current shell. You can also add it to your shell profile.

```sh
lowen() { "/Applications/Lowen.app/Contents/Resources/engine/.venv/bin/lowen" "$@"; }
lowen
```

In Settings, check for updates or turn on **Menu bar** to show the full-color Lowen logo with status and controls. Updating the app keeps the existing model files. To uninstall, quit Lowen and move the app to the Trash. Model files and saved chats remain on disk. Remove the shell function if you added it.

## Three ways to use Lowen

| Choose | How to start |
|---|---|
| **Terminal** | Follow the [quick start](#quick-start), then run `lowen` to chat or `lowen --offline` to keep tools off. For one answer, use `lowen run "Explain tides in two sentences."` |
| **Agents and apps** | [Start the local API server](#use-it-from-apps) and connect OpenCode, Claude Code, Codex CLI or another compatible client. |
| **Mac app** | [Download and install](#install-the-mac-app) for chat, file import, optional local history, benchmarks and the API server. |

The CLI and server work independently of the Mac app. On a Mac with limited RAM, close the current session before starting another.

In the Mac app you can draft your next message while the model loads or replies. Press Return to send it once the reply finishes. You can also [import text from documents and images](macos/README.md) and review it before sending.

Both interfaces start with low thinking, web search and file tools. Use Settings or `--no-web` and `--no-files` to turn them off independently. Enable local commands in Settings or with `lowen --commands`. The app remembers your choices. The globe turns off online searches and page reads. Review each file action and command before it runs. To keep future conversations on disk, turn on **Conversations → Save on this Mac**. [Check what gets saved](macos/README.md#conversations).

## Quick start

**Installing from source** · Skip this section if you installed the [Mac app](#install-the-mac-app).

Lowen streams experts from the SSD without further quantizing the weights. The Qwen4-35B-A3B model files occupy 36.81 GB on disk. See the [changelog](CHANGELOG.md) for version history.

You need an **Apple Silicon Mac** (M1 or newer), Git and [Python 3.12 or newer](https://www.python.org/downloads/). The first model download needs **40 GB of free space** after installation. If you already have the model, you can reuse it.

### 1. Install Lowen

Choose one method. Both keep Python dependencies inside the project and register only the `lowen` command for your user account. Keep the project folder in place. The installer adds one PATH line to your zsh or Bash login profile.

**With an AI assistant** · Copy this prompt into Codex, Claude Code or Cursor on your Mac.

```text
Install Lowen on my Mac from https://github.com/ferdinandobons/lowen.
Reuse my checkout and model files if available. Follow AGENTS.md.
Check disk space and ask before downloading Qwen4 and its n-gram table
from Hugging Face (ISTA-DASLab, about 37 GB including tokenizer files).
After I agree, use sh scripts/install.sh --download-model.
Verify the model with doctor and check that lowen works in a new
Terminal window outside the project. Tell me how to start a chat.
```

**Manually** · Open Terminal and run this once. Type **y** to download the weights, n-gram table and tokenizer together. Press Enter to skip. The installer checks existing models locally.

```sh
git clone https://github.com/ferdinandobons/lowen.git ~/Lowen &&
cd ~/Lowen &&
sh scripts/install.sh &&
export PATH="$HOME/.local/share/lowen/bin:$PATH"
```

Skipped the download or lost your connection? Run `sh scripts/install.sh model` in the project folder to resume without reinstalling. The source installer checks configuration and tokenizer files before fetching the weights. If an older installer skipped JSON files, [see the recovery steps](docs/MAC_QUICKSTART.md#troubleshooting).

Already cloned the repository? Run `sh scripts/install.sh` from your existing project folder and use that folder in place of `~/Lowen` below. If installation stops before printing a result, fix the reported error and run the installer again.

### 2. Check whether the model is ready

Look for the `result` line in the installer output. By default the installer looks in `~/models/Qwen4-35B-A3B-GSQ`.

| Result | Next step |
|---|---|
| `platform ready` | Your Mac passed the platform check. If you have the model elsewhere, use the instructions below. Otherwise [download Qwen4-35B and verify the files](docs/MAC_QUICKSTART.md#2-download-the-model-files-about-37-gb-on-disk). Return here when the check says `ready`. |
| `ready` | The model passed the checks. Go to step 3. |
| `NOT ready` | Read the problem above the result. [Troubleshooting](docs/MAC_QUICKSTART.md#troubleshooting) covers common setup errors. |

<details>
<summary>Already have the model elsewhere?</summary>

Skip the download. Set the path to the folder containing `config.json` and `gsq.json` in your Terminal window. Replace the example path with yours and repeat the `export` line in each new window.

```sh
export LOWEN_MODEL="/path/to/model-folder"
.venv/bin/lowen doctor --model "$LOWEN_MODEL"
```

</details>

**Available RAM at startup.** For Qwen4 GSQ, allow at least **3.47 GB available** on any supported Mac. The [smallest automatic plan](docs/USAGE.md#local-memory-planning) covers 4,096 tokens, a 500 MB expert cache and 500 MB of headroom. Larger fixed settings can raise the minimum. If the plan cannot fit, Lowen stops before loading and reports how much RAM to free. Check with `lowen doctor --model ~/models/Qwen4-35B-A3B-GSQ`. Long prompts can need more memory.

If you work with other apps open, you can try the [experimental adaptive expert cache](docs/USAGE.md#adaptive-expert-cache-on-mac-experimental). It can release cache memory during a session. The default still uses the startup plan.

Run `lowen benchmark` for a short local check. [Sharing a result on GitHub](docs/BENCHMARK.md) is optional. No background telemetry or GitHub account is required.

[Using a 16 GB Mac? Check the automatic cache settings and memory budget.](docs/MAC_QUICKSTART.md#can-i-use-a-16-gb-apple-silicon-mac)

### 3. Start a chat

Standard chat can search [Parallel](https://docs.parallel.ai/integrations/mcp/quickstart) and open public HTTPS pages automatically. **Search queries and page requests leave your Mac.** No API key is needed for light use. [Choose a different search provider](docs/USAGE.md#web-search) or use **`lowen --offline`** for a chat without tools. Local file actions require approval.

To try fewer speculative SSD reads during generation, use `lowen --prefetch-history` with Qwen4 GSQ. This experimental option is off by default. It leaves the model weights and expert selection unchanged. See [engine options](docs/USAGE.md).

Once the check says `ready`, open Terminal in any folder and run this command. No environment activation is needed.

```sh
lowen
```

For optional local commands on macOS, use `lowen --commands`. Review each action and keep a dedicated folder. Approved scripts can overwrite files there. See [tool limits](docs/USAGE.md#local-commands).

When you see `[You]`, try **Explain why the sky is blue in two sentences.** Type `/stats` to see speed and memory, `/help` for commands or `/exit` to quit. The first reply can take longer while the model reads the prompt.

To connect an app instead, see [Use it from apps](#use-it-from-apps).

### Upgrade or uninstall

For an existing clean checkout on `main`, exit chat, stop any running server and run these commands from the project folder. Existing model files can be reused.

```sh
git pull --ff-only
sh scripts/install.sh
.venv/bin/lowen --version
```

If you are upgrading from v0.1.0, use `lowen` in place of `lowen chat`. The dashboard and `monitor` command have been removed. The local API server accepts larger connection bursts and still runs one generation at a time.

To uninstall the package from this project environment, run `.venv/bin/python -m pip uninstall lowen`. To remove the shortcut, remove the `# Lowen` PATH line from your shell profile and the `~/.local/share/lowen/bin/lowen` symlink. This leaves the model files, project folder and your data in `~/.lowen` intact.

## What makes Lowen different

Lowen now uses Metal automatically to prepare large Q5_K weights on compatible Macs. The app and CLI read the same model files. You can keep your existing download.

On an 8 GB M2 Air with a 500 MB expert cache, model preparation averaged **3.65 s with Metal and 4.94 s with tiled CPU packing** in the same build. All eight short replies matched. Peak memory averaged 6.8 MiB higher with Metal. This measures one stage of startup. [See the method, memory use and first-token timings](docs/ENGINEERING.md#model-preparation-on-apple-silicon).

Lowen combines four techniques to run the published Qwen4 weights on an 8 GB Mac.

- **Keep expert reads safe.** Pending SSD reads retain their destination buffers. If loading is interrupted, a completed buffer cannot be recycled twice on retry. Invalid expert frequency profiles are ignored.
- **Read only the parts needed now.** The most frequently used experts stay in RAM. The engine starts likely SSD reads while the GPU works and gives confirmed requests priority. A wrong prediction costs time, never a skipped calculation.
- **Compute directly on the published expert weights.** Metal kernels handle the mixed quantization formats without creating a second converted model.
- **Keep the conversation ready.** A follow-up can reuse work from the previous turn. Short side requests can leave a longer conversation in memory when space permits.

In [experimental long-document tests](docs/ENGINEERING.md#long-document-tests), the first token arrived about **33% sooner** on both code and Italian prose. In a separate eight-session test, optional automatic selection reduced the first wait from 390 to 269 seconds on code. The follow-up started about 0.15 seconds later on average and used slightly more memory. Writing speed is reported separately below.

## No shortcuts

The main file alone exceeds the Mac’s RAM. Here is what the exact GSQ path preserves when memory is tight.

| Common shortcut | Lowen |
|---|---|
| Skip experts, or use fewer than the model asks for (lower top-k) | every routed expert is read and computed |
| Swap a missing expert for a cached one, or guess its output | never: a missing expert is always read from the SSD |
| Re-quantize the weights smaller (2-bit, 1-bit) | the published [ISTA-DASLab GSQ file](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) is used exactly as released (3-bit IQ3_XXS) |
| Let results change when the cache is small | 1,000 of 1,000 MMLU answers and log-probabilities identical, to the last bit, at any cache size |

**The proof:** the same file in llama.cpp, which reads it whole on a 32 GB machine, gives perplexity 7.22 and MMLU 80.0 %.
Lowen on the 8 GB Mac gives 7.27 and 79.4 %. The small gap is number precision inside the two engines, not skipped
work (details in [Results](#results-in-detail)).

**Where the speed comes from:** what is read, when, and how. The model's experts stay on the SSD; the ones used most stay
in a cache sized at startup (1.5 GB in our reference run). The next ones are read early, while the GPU works; custom Metal kernels compute directly on the
published file. Everything we built and measured: **[docs/ENGINEERING.md](docs/ENGINEERING.md)**.

## Why not just a small model?

On an 8 GB Mac the usual choice is a small model that fits in memory. It is much faster. It also knows less. Same 1,000
MMLU questions, same scoring, both in llama.cpp:

| Model | Fits in 8 GB as is? | MMLU (1,000 questions) |
|---|---|---|
| Qwen3-8B (Q4_K_M, about 5 GB) | yes | 70.6 % |
| **Qwen4-35B (GSQ IQ3_XXS, 36.81 GB including the table), with Lowen** | **no, so Lowen streams it** | **79.4 %** (llama.cpp on the same file: 80.0 %) |

About 9 points more, in exchange for speed. Use a small model when you need fast chat. Use Lowen when the answer
matters more than the wait: jobs you start and come back to, coding agents working in the background, private documents
that must stay on your Mac.

## Fast or exact: every engine chooses

When a model is bigger than memory, something has to give: speed, quality, or the memory you need. There is no best
engine. Each one picks a trade-off.

| Engine | Speed | Answers | Memory needed | Pick it when |
|---|---|---|---|---|
| **Lowen** | 5.3 tokens/s | **exact** | **8 GB Mac** | you want the full model on a small Mac |
| smol-metal | 12.4 tokens/s ¹ | approximate: skips or replaces missing parts | 8 GB Mac | speed matters more than exact answers |
| Strata (Compact) | 6.65 tokens/s ² | approximate: a lighter model (89.3 % agreement ¹) | 8 GB PC with NVIDIA | Windows, speed first |
| llama.cpp, mlx-lm | fast | exact | most of the model in memory | the model fits in your memory |
| DwarfStar (ds4), Swiftlet | fast (about 70 tokens/s in memory ¹) | exact | 16-24 GB or more | you have a bigger Mac |

¹ the authors' own numbers, not reproduced by us. ² measured by us on a PC with 8 GiB.

These figures span different machines, models and settings. A direct speed comparison requires the same hardware, weights and workload.

We measured the effect of skipping experts inside Lowen. For each token, the model picks 8 experts and
gives each one a weight. "Skipping" means: if an expert is not in memory and its weight is small, leave it out instead of
reading it from the SSD. The bigger the cut-off, the more is skipped and the faster it goes.

| What is skipped | Correct answers (MMLU, 1,000 questions) | Same answer as the full model |
|---|---|---|
| **nothing (Lowen)** | **77.3 %** | **100 %** |
| experts with weight under 7 % | 76.5 % | 92 % |
| experts with weight under 10 % | 69.9 % | 79 % |
| experts with weight under 15 % | 30.9 % | 34 % |

Measured on Qwen4-35B (MLX 4-bit version), with 15 % of the experts in memory. A little skipping costs almost nothing;
more skipping, where the real speed-up is, makes quality fall fast. Lowen uses every selected expert in exact mode. Numerical differences between engines can still change an answer.

## Is it for you?

| Good fit | Not a good fit |
|---|---|
| You have an 8 GB Apple Silicon Mac and want a strong model that runs fully offline | You want fast chat: a small model that fits in memory answers much faster |
| You want local-only chat with `lowen --offline` | Your Mac has enough memory for the whole model: an in-memory engine (llama.cpp, mlx-lm, ds4) is faster |
| You can wait: 5 tokens/s is about 18,000 tokens an hour, fine for jobs you leave running | You need long prompts read fast: the prompt is read slowly |
| You want to keep the published weights without further quantization | You have a PC, or a Mac with an Intel chip: not supported |

## Standalone tools

Files default to `~/.lowen/files`. To select an existing folder instead, run the following command from that folder.

```sh
lowen --folder .
```

Thinking defaults to `low`. Reasoning and answers appear as they are generated. Use `/thinking hide` to hide reasoning, `/thinking off` to disable it and `/stats` to check memory and speed.
Avoid sending sensitive prompts or private links when web tools are enabled. Reading or creating a local file requires a code. Approving a file read pauses web access until `/new`.
See [permissions and limits](docs/USAGE.md#standalone-tools).

On macOS, chat, the API server and the benchmark check for an active session before loading another model. In Terminal, press Enter to cancel, type `keep` to run both or `close PID` with the displayed number to stop the other session. Closing can interrupt work and discard unsaved chats.

## Use it from apps

After installation, exit any terminal chat with `/exit` or choose **End Chat & Unload** in the Mac app. Run this command in a new Terminal window and leave it open while your agent connects. Replace the model path if you chose a different folder.

```sh
lowen serve --model ~/models/Qwen4-35B-A3B-GSQ
```

Add `-v` to see [prefill and generation speeds](docs/USAGE.md#server-speed) in the terminal while the server works. Add `-q` to suppress progress.

`lowen serve` starts a server on your Mac only. It speaks the **OpenAI** API (chat and Responses) and the
**Anthropic** API, with streaming and tool calling. See [app setup instructions](docs/USAGE.md#coding-agents).

| Setting | Value |
|---|---|
| Address for OpenAI clients | `http://127.0.0.1:8000/v1` |
| Address for Anthropic clients | `http://127.0.0.1:8000` |
| API key | anything (it is not checked) |
| Model name | anything (the server has one model) |

| App | How to connect |
|---|---|
| Your scripts (`openai` or `anthropic` Python packages, `curl`) | the address above |
| Chat apps (Open WebUI, LibreChat) | add an OpenAI connection with the address above |
| Pi coding agent | configure an OpenAI-compatible provider with the address above. See [setup](docs/USAGE.md#coding-agents). |
| Claude Code | set `ANTHROPIC_BASE_URL=http://127.0.0.1:8000`; [full setup](docs/USAGE.md#coding-agents) |
| OpenAI Codex CLI | a provider in `~/.codex/config.toml` with `base_url = "http://127.0.0.1:8000/v1"` and `wire_api = "responses"`; [full setup](docs/USAGE.md#coding-agents) |
| OpenCode, Cline, Continue, Aider, Zed | an "OpenAI compatible" provider with the address above |

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
r = client.chat.completions.create(model="local", messages=[{"role": "user", "content": "Explain tides in two sentences."}])
print(r.choices[0].message.content)
```

**Coding agents need patience.** An agent first sends a long prompt with its instructions and tools (1,000 to 30,000
tokens, depending on the agent). The model reads all of it before the first word: on an 8 GB Mac that takes from seconds
to minutes. After that, each turn reads only what is new. Raise your app's time limit. Making long prompts fast is our next
goal. The server handles one answer at a time.

To try experimental [image input](docs/IMAGES.md), add `--vision FILE` to `lowen serve`. The server reads text only by default.

## Results in detail

Measured on a MacBook Air M2, 8 GB, internal SSD, with the ISTA-DASLab file used exactly as published.

| What | Result |
|---|---|
| Speed | **5.3 tokens/s** with other apps closed (5.29 and 5.30, medians of 60-second windows in two 10-minute fixed code runs); about 5.0 with a chat app open |
| Memory used by Lowen | **about 4 GB**, as macOS counts it (4.17 GB median, 4.21 GB peak over 10 minutes; 1.9 GB always in memory + 1.5 GB cache + working space). Very long prompts, such as those of coding agents, need more while they are read: we are measuring and reducing this |
| Swap | none with other apps closed (0 pages over 10 minutes) |
| Read from the SSD | about 158 MB per token |
| Same answers whatever the cache | 1,000 of 1,000 test questions give the same answer and the same probabilities, to the last bit, with a small or a large cache, with or without early reading |
| Quality vs llama.cpp on the same file | perplexity 7.27 vs 7.22 (+0.66 %); MMLU 79.4 % vs 80.0 % |

What to keep in mind:

- **Speed depends on the text.** These runs feed a fixed code sequence one token at a time after a warm-up (teacher forcing). In a separate free-generation run with Codex open, Lowen decoded at **4.51 tokens/s** and reached the 256-token limit. The 58-token Python request took 7.7 s to the first token after loading. See the [reproduction command](docs/MAC_QUICKSTART.md#4-measure-the-speed-yourself-optional). Ten-minute runs on other kinds of text are
  still to do.
- **Reading your prompt is slow.** About 19 s for 700 tokens. A long document takes minutes before the first word.
- **Other apps cost speed.** On 8 GB, an open chat app or browser takes memory: speed drops to about 5.0 tokens/s and
  macOS starts to swap.
- **Quality vs llama.cpp:** the small gap comes from number precision inside the two engines, not from skipped work. Our
  pre-registered MMLU limit was 0.5 points; we missed it by 0.1 points. llama.cpp's own build options move its score
  between 79.0 % and 80.0 %.

### Community benchmarks

[@jlacerte](https://github.com/jlacerte) ran `lowen benchmark` twice on an **M4 Pro with 24 GiB of RAM** using Lowen 0.5.1 and Qwen4-35B-A3B-GSQ. Both runs measured 64 tokens and reported 0 MB of swap-out.

| Report | Expert cache | Decode speed | Time to first token | Peak MLX memory |
|---|---:|---:|---:|---:|
| [#3](https://github.com/ferdinandobons/lowen/issues/3) | 11.42 GB | 19.555 tokens/s | 0.669 s | 13.492 GB |
| [#4](https://github.com/ferdinandobons/lowen/issues/4) | 2.55 GB | 14.369 tokens/s | 0.708 s | 4.592 GB |

These short runs do not measure sustained speed over 10 minutes as the M2 Air tests above do. Peak MLX memory covers MLX allocations only.

## How it works

Lowen is not a general engine with a small-memory mode. It is built for one machine, an 8 GB Apple Silicon Mac. We
measured the Mac first, then built each part to fit it, and checked every change.

| We measured | We built |
|---|---|
| How fast the Mac's SSD reads at each read size | reads aligned to the Mac's 16 KB pages, one request per model part, a separate queue for urgent reads |
| How much memory macOS really leaves free on 8 GB | a cache with a hard byte limit; 1.5 GB is faster than 1.9 GB when other apps are open, because macOS swaps less |
| What the model will need next | early reading guided by the model's own next step: data read per token from 372 MB to 301 MB; with the compressed file and the other changes, 158 MB today |
| How the published file is laid out | custom GPU kernels that compute on it directly; nothing converted, 811 checks against the reference reader |
| How long prompts are read | prompts read in large chunks: 700 tokens from 101 s to 19 s |
| What coding agents send | two saved prompt states, so a short side request does not erase the main conversation: next turn from 93 s to 3.3 s |
| Where every millisecond of a token goes | 80 ms of GPU work is the floor; the rest is what we work on now |

**How we check:** answers must stay identical to the bit (1,000 of 1,000 test questions); quality is compared with
llama.cpp on the same file. Sustained writing tests run for 10 minutes per configuration. Document tests time a fixed input and response length.
Most ideas we test do not pass, and they are not adopted.

Lowen **combines known techniques** and tunes them for very small memory. We do not claim a new method.

## FAQ

**Can I run a 35B model on an 8 GB Mac?**
Yes. Lowen runs Qwen4-35B-A3B (15.05 GB of main weights on disk plus a 21.76 GB table) on a MacBook Air M2 with 8 GB, using about 4 GB of memory, at
5.3 tokens/s on the fixed code benchmark. The model is a Mixture of Experts: only 3B of its 35B parameters work on each word, so the engine keeps the
rest on the SSD and reads the experts it needs, while the GPU works.

**Is the output the same as the original model?**
Across the cache sizes tested in Lowen, all 1,000 MMLU answers and log-probabilities matched bit for bit.
The engine keeps the published GSQ weights and computes every routed expert. Other engines can differ in numerical precision.

**How is it different from llama.cpp, Ollama, LM Studio or mlx-lm?**
Lowen targets a specific case, running a model much larger than unified memory. It streams experts from the SSD
and keeps frequently used ones in a cache of up to 1.5 GB by default on the 8 GB Mac. We have yet to benchmark every engine on that same setup.

**Does it work with coding agents and chat apps?**
Yes. `lowen serve` speaks the OpenAI API (Chat Completions and Responses) and the Anthropic API, with streaming and
tool calling. Setups for Claude Code, Codex CLI, OpenCode, Cline, Zed, Open WebUI and others are in
[docs/USAGE.md](docs/USAGE.md).

**Does it need the internet?**
After the model download, local inference works offline. In interactive Qwen4 GSQ, the chosen search service receives queries and websites receive page requests automatically. External clients have their own network settings.

**Which Macs are supported?**
Apple Silicon Macs (M1 or newer). We tested a MacBook Air M2 with 8 GB. Macs with more RAM can use a larger cache, as shown in the [M4 Pro results](#community-benchmarks). Intel Macs, Windows and Linux are not supported.

**Will other models come?**
Yes, that is the goal: big models on the Macs people already own. Qwen4-35B is the first.

## Credits

- The model weights: Qwen (Qwen4-35B-A3B) and [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
  (the compressed file). Its quality against the full-precision model is their claim; we measure against their file.
- Ideas we build on: caching and reading from the SSD come from many earlier projects and papers.

## Documents

- [docs/MAC_QUICKSTART.md](docs/MAC_QUICKSTART.md): download Qwen4-35B and run the benchmark, step by step.
- [docs/ENGINEERING.md](docs/ENGINEERING.md): how it is built for the Mac, and how we check every change.
- [docs/USAGE.md](docs/USAGE.md): install and every setting.

**Did it run on your Mac?** Open an issue with the output of `lowen doctor --json` and the speed you saw. Results
from other Macs (M1, M3, M4) are the most useful contribution right now.

License: MIT.
