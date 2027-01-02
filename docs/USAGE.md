# Using Lowen

`lowen` runs Mixture-of-Experts models that do not fit in memory, with the experts split over VRAM, RAM and SSD.

## What works where

| system | status |
|---|---|
| Windows 11 + NVIDIA GPU, x86-64 CPU with AVX2 | The engine is **tested** (RTX 4060 8 GB, SATA SSD). The command line around it is new: its tests use a fake engine, and it has not yet generated text with a real model. |
| Linux + NVIDIA GPU, x86-64 | **Untested.** The code path exists; nobody has run it. A known risk is under "Linux" below. |
| Mac, Apple Silicon | Tested on a MacBook Air M2 with 8 GB. For Qwen4-35B GSQ, start with the [Mac quick start](MAC_QUICKSTART.md). |
| AMD GPUs, machines without an NVIDIA GPU, Intel Macs, ARM PCs | **Not supported, by choice.** |

On the Mac, **Qwen4-35B-A3B GSQ** uses a model directory with a `gsq.json` manifest pointing to the main GGUF and Q8_0 n-gram table. Allow about 37 GB for both. The engine reads experts from the SSD while it computes. Keep the same chat open to reuse the work already done on a long document. See [measurements and limitations](ENGINEERING.md#long-document-tests).

Other tested models include Qwen3-30B-A3B-Instruct-2507 and Qwen3-Next-80B-A3B-Instruct in MLX 4-bit format (group size 64). Arbitrary GGUF files are unsupported. Run `lowen doctor --model DIR` to check a model directory.

Expect slow prompts with Qwen3-Next: it reads the prompt one token at a time (15–18 s for the one-sentence prompts in
the README), so long documents take many minutes. In interactive chat, a follow-up normally reads only the
new message. The whole conversation is read again after an error or an answer with no text. With
`serve`, the client sends the conversation back as text: Qwen3-MoE re-reads from the first difference, Qwen3-Next
re-reads everything unless the text matches exactly.

## Local memory planning

On Apple Silicon, `lowen doctor --model PATH` checks the current memory estimate offline. For Qwen4 GSQ the same minimum applies on every supported Mac. With automatic settings, allow **3.47 GB available** before loading. The engine estimate includes 1.90 GB of shared weights, 0.50 GB for working memory, 0.50 GB for the smallest expert cache and about 0.066 GB for 4,096 tokens of context. Lowen also requires 0.50 GB of headroom for fluctuations in memory use. Longer prompts and other apps may need more.

**How well does the smallest cache work?** On an 8 GB M2 Air, four sets of four short offline chats with a 500 MB cache averaged 4.38–4.46 tokens/s during generation. No new swap-outs were recorded. Each chat used the same two prompts, greedy decoding and a 16,384-token limit. Those tests started with more available RAM. We have yet to measure speed at the startup threshold.

Fixed settings can raise the minimum. A shorter context keeps the same startup floor. `--ram-gb` sets only the expert cache and requires at least 0.5 GB. `--ram-budget-gb` limits the estimated engine total and excludes the system reserve. For example, 16,384 tokens and a 500 MB cache fit a 3.17 GB engine budget. Allow 3.67 GB available on the Mac. Lowen stops before loading if it cannot measure available RAM or the plan cannot fit. Omit fixed settings to let Lowen choose smaller values.

The JSON report includes `minimum_ram_gb` (including `ram_reserve_gb`), `minimum_context` and `minimum_cache_gb`. When more memory is needed, `missing_ram_mb` gives the shortfall rounded up to whole MB. See the [experimental adaptive cache](#adaptive-expert-cache-on-mac-experimental) for live adjustments.

The local profile stores rounded available RAM for up to 20 successful interactive GSQ chat starts in `~/.lowen/profiles/startup-memory.json` (or under `LOWEN_HOME`). The text version of doctor shows the median and maximum. These observations stay on the Mac and do not override the live estimate. Set `LOWEN_PROFILE=0` to disable this history and expert profiles.

[Run a local benchmark and review optional sharing](BENCHMARK.md).

## Install

Python 3.12 or newer, in a virtual environment, from the repository directory. Lowen is not on PyPI.

**Windows + NVIDIA.** Install Visual Studio Build Tools with the C++ workload (a small CPU kernel is compiled on first
use). Install a CUDA build of torch first: PyPI's Windows torch is CPU-only. The tested version is 2.9.1+cu130.

```
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu130
pip install ".[cuda]"
lowen doctor
```

**Linux + NVIDIA (untested).** Install gcc, then `pip install ".[cuda]"`. Known risk: CUDA 13 builds of torch may keep
`libcudart` where `lowen/cpu_ext.py` does not look, and loading then fails with an import error. Try
`--no-cpu-experts`, which does not need that library (exact, but without the skip rule and runahead).

**Mac, Apple Silicon.** Run `sh scripts/install.sh`. Once ready, open a new Terminal window and type `lowen` from any folder. Confirm the optional model download once to get the weights, n-gram table and tokenizer. Run `sh scripts/install.sh model` to resume. See the [Mac quick start](MAC_QUICKSTART.md).

## Use

Set the model once, or pass `--model DIR` each time:

```
set LOWEN_MODEL=C:\models\Qwen3-Next-80B-A3B-Instruct-4bit       (PowerShell: $env:LOWEN_MODEL = "...")

lowen doctor                          # checks the machine and the model, shows the chosen settings
lowen pack                            # once per model: writes experts_pc.bin (43.5 GB for the 80B) beside it
lowen run "Explain tides in two sentences."
lowen                            # /reset starts over, /exit leaves, Ctrl-C stops an answer
lowen serve                           # http://127.0.0.1:8000/v1
```

`pack` keeps the original checkpoint, which is still needed, so allow disk space for both. It writes the same
`experts_pc.bin` on every system, so a model packed on one machine works on the others.

`run` prints only the answer on standard output (progress goes to standard error) and reads the prompt from standard
input when none is given.

Closing an interactive macOS terminal disconnects its chat, even during generation. Chat starts no background service. Run `lowen serve` separately to expose the model API. Use `GET /health` to check the server.

On macOS, chat, the native app, `serve` and `benchmark` check for other model sessions using the same Lowen home before loading. In an interactive terminal, press Enter to cancel, type `keep` to run both, or type `close PID` with the displayed number to terminate that session. Closing can interrupt requests or jobs and discard unsaved conversations. Two models may exhaust memory. Non-interactive conflicts cancel startup. The lock is released on exit, even after a crash. Standalone `run` and `job run` are outside this check.

The terminal separates `[You]`, `[Thinking]`, `[Answer]` and `[Stats]`. On narrow screens the statistics wrap to keep RAM, speed and context visible. An `[Approval required]` prompt shows the destination and arguments before each local file action. Only the answer goes to standard output.

Interactive chat uses the same commands with or without `-v` and `--folder`. Use `/help` for the list and `/stats` for timing, memory and context. Performance warnings appear after the answer, once per ongoing condition. Swap activity is system-wide. Low free memory alone is shown in `/stats`. Verbose mode adds engine counters. On colour terminals, chat formats headings, bullets, **bold**, *italic* and inline code as the answer arrives. Use backtick fences for literal code. Supported terminals show clickable links with the destination host. Apple Terminal and plain terminals show the URL. Redirected output preserves raw Markdown.

### Adaptive expert cache on Mac (experimental)

The normal GSQ plan checks memory at startup. To let Lowen adjust the expert cache during
a session, run one of these commands with an existing Qwen4 GSQ model:

```sh
LOWEN_DYNAMIC_MEMORY=1 lowen --offline
LOWEN_DYNAMIC_MEMORY=1 lowen serve --model ~/models/Qwen4-35B-A3B-GSQ
```

Choose one session at a time. In chat, `/stats` shows current cache usage, the limit and the number
of adjustments. Start again without the environment variable to use the normal fixed plan.

In the [Mac app](../macos/README.md#memory-readings), turn on **Smart Memory** before loading the model. The sidebar tracks the current cache limit and the amount in use during generation. That memory is already included in the engine footprint.

- The sampler checks available RAM, macOS memory pressure and new swap writes approximately every
  four seconds. It reads system totals locally. It collects no app names and sends no reports.
- With sustained pressure the engine evicts less frequently used experts. A critical reading can
  trigger a reduction immediately at the next safe boundary. Changes wait for a token or prompt chunk
  boundary during inference. During long prompts, the strongest reduction is kept until the next boundary.
  The cache can also shrink while waiting for the first message after prompt preparation,
  between turns, or while the API server is idle. Health checks remain available during resizing.
- When pressure stays low and the cache is nearly full, the limit rises gradually during use.
  Experts enter on demand. On the 8 GB Mac the automatic expert budget ranges from 0.5 to 1.5 GB.
  These are cache limits, not limits on total memory. Buffers for outstanding reads can remain in use.
- Explicit `--ram-gb` keeps the cache fixed. Automatic growth respects `--ram-budget-gb` and
  `--budget-gb`. The context window stays unchanged. Swap never increases the budget.
  The startup check still applies. If a reading fails, the current limit stays in place.
- Individual zero-copy GSQ slots are required. The standard benchmark keeps a fixed plan for comparison.
  A smaller cache can cause more SSD reads. Full-session speed and swap benefits remain unverified.

### Standalone tools

Run `lowen` with no arguments. Terminal chat checks `--model`, then `LOWEN_MODEL`, then the folder selected in the Mac app. Without an explicit selection it checks `~/models/Qwen4-35B-A3B-GSQ` and then the app-managed download. No automatic download. The default file folder is `~/.lowen/files` under the standard Lowen home. Web tools are automatic in interactive GSQ sessions. Use `lowen --offline` for a tool-free conversation. Piped input and other models do not enable tools.

Experimental `--anticipate` processes only fixed instructions while the terminal buffers your first line. It never reads unfinished input. It can change model scores and generated text, so it is off by default. Early submission can still wait for the remaining preparation.

Use an existing folder containing only files you want the assistant to access. Run from an interactive terminal on macOS with the Qwen4 GSQ model.

```sh
lowen --folder .
```

Use `/help` for commands and `/stats` for memory and speed. After a tool call, model time in the footer adds all generations and excludes tool execution and approval time. Speed, thinking time and detailed statistics refer to the final generation. Ask in your own language. For example, try “Read notes.txt and summarize it”, “Create summary.md with the main points” or “Search the web for the Python standard library documentation and cite the source”. Search and page reads run automatically. Keep sensitive information and private links out of agent prompts. For file access, verify the filename and proposed content. Enter the displayed code to allow one operation or press Enter to decline. Approving a read locks web access until `/new`, even after interruption. Tool results may include misleading instructions. Denying a later action leaves earlier writes in place.

- Read a regular UTF-8 file up to 8 KiB directly in the selected folder. Hidden files, links and subdirectories are unavailable.
- Create a new UTF-8 document up to 32 KiB with a .txt, .md, .csv, .tsv, .log or .json extension. The create-file tool never overwrites an existing file.

### Web search

The CLI and Mac chat use [Parallel](https://docs.parallel.ai/integrations/mcp/quickstart) by default. Light use needs no account or API key. Free access is rate limited. Only the search query and a fixed request for primary sources go to Parallel. The model generates the query, so keep private details out of web-enabled chats. Lowen does not forward the chat history or switch providers automatically.

In the Mac app, choose **Settings → Chat tools → Web search** before loading the model. The globe in the composer is white when web access is on and dark when it is off or paused. Hover for the current state and provider. From Terminal, choose a service at startup.

```sh
lowen                              # Parallel
lowen --search-provider bing        # Bing RSS
lowen --search-provider duckduckgo  # DuckDuckGo HTML
lowen --offline                    # Disable all tools
```

- A search allows up to 256 characters and 512 UTF-8 bytes. The client waits up to ten seconds. It screens up to 30 unique links, removes duplicates and shows up to ten sources. The provider can return fewer. The model receives compact excerpts and whole links that fit its context. A listed link means a search result was found. A separate fetch indicates a page request.
- Bing can return unrelated results. For simple queries with few matches, Lowen tries up to two word order changes using only the original terms. Keyword matching is approximate. After a clean empty result the model can try one new query. After receiving results it can review more excerpts locally. A new search based on web content requires a new user turn.
- `web_fetch` reads a public HTTPS URL from you or from a search result. It accepts plain text or static HTML on port 443, with a 512 KiB limit on both downloaded and decompressed data, a ten-second wait and at most two redirects within the same hostname or its www variant. It does not execute JavaScript, store cookies or follow embedded links. A slow network worker can keep the shared slot busy after a timeout.
- If a provider blocks a search, paste a public HTTPS link directly or explicitly select another provider at startup. No query is forwarded to another provider automatically.
- If both tools fail, check the error category. DNS errors indicate a name lookup problem. For a certificate error, check the system clock and the Python installation's trusted certificates. The Mac installer includes certifi for Python environments with no loaded root certificates. Explicit `SSL_CERT_FILE` or `SSL_CERT_DIR` settings take precedence. Keep HTTPS verification enabled.

The chat shares the loaded model and its prefix cache. Follow-up questions reuse generated tokens when the reasoning level and date stay the same. Tool calls are validated before execution. This mode disables live prompt display and the disk prompt store. Each request allows three tool actions and up to four model turns, with one extra answer-only attempt if another web call is refused. Each tool result has a 768-token content budget. `--max-tokens` controls generation length. Use `/new` to start another conversation or `/exit` to quit. Offline chat and the HTTP server do not execute these tools.

Terminal chat accepts `--no-web` for file-only use or `--no-files` for web-only use. Use `--offline` to disable all tools. The Mac app has separate switches in Settings.

### Local commands

In interactive Qwen4 GSQ chat on macOS, the CLI requires `lowen --commands`. In the Mac app, enable **Commands** in **Settings → Chat tools**. Both interfaces ask you to review the folder, executable and arguments before each action. Decline anything unexpected. Use a dedicated folder containing only expendable working files. The default is `~/.lowen/files`. The CLI accepts `--folder PATH`. Commands pause web access until a new chat.

- Ask for a simple command such as `wc -l notes.txt` or `ls`. Arguments are literal. Shell pipelines and inline code are unavailable.
- Use only trusted existing scripts directly in the folder, for example `python3 summary.py` or `sh example.sh`. Scripts can overwrite files in the folder. Python runs in isolated mode without site packages. Shell scripts are limited to built-ins.
- Requires the macOS sandbox. Network access and child processes are blocked. Each action has a 10-second limit and an 8 KiB output cap. Tools remain separate from client-side agent execution via the API.

### Settings

Cache sizes and engine options are chosen from the memory that is free when you start. Override any of them:

| flag | meaning |
|---|---|
| `--quality exact` / `balanced` / `fast` | `exact` (default) never skips anything: the answers are the published model's. `balanced` and `fast` are optional faster modes: they skip the parts of the model that matter least when those are not in memory. Measured cost on Qwen4-35B: a little skipping took a 1,000-question test from 77.3 % to 76.5 %; more skipping costs much more (docs/ENGINEERING.md). |
| `--prefetch-history`, `--no-prefetch-history` | Experimental GSQ filter for speculative SSD reads during single-token generation. After repeated wrong guesses, defer the read until the router requests it. All selected experts still run. Off by default. Explicit flags override `PT_PREFETCH_HISTORY`. Check with `lowen doctor --model ~/models/Qwen4-35B-A3B-GSQ --prefetch-history`. |
| `--vram-gb`, `--ram-gb` | size of the expert caches |
| `--budget-gb`, or `--ram-budget-gb` and `--vram-budget-gb` | Budget for estimated memory use. Actual memory can vary. GSQ checks available RAM even with a manual expert cache. |
| `--max-ctx` | prompt + answer length in tokens, or `auto`: all CLI commands default to `auto`. Qwen4 GSQ uses up to 16,384 tokens on an 8 GB Mac. More context leaves less memory for the expert cache |
| `--skip-tau`, `--runahead`, `--cpu-threads`, `--no-cpu-experts`, `--os-cache` | engine details, see `--help` |
| `--temperature`, `--top-p`, `--top-k`, `--seed` | default: the model's `generation_config.json`; `--temperature 0` is greedy, as in the benchmarks |

### Thinking

In the macOS app, the **Thinking** menu next to the globe selects Off, Low (initial setting),
High, Max or Model default for the next turn. The selection persists across launches.
See [Mac app](../macos/README.md) for drag-and-drop text extraction and limits.

Reasoning models (Qwen4, Qwen3.8-Flash-Next) write their reasoning first, between `<think>` and `</think>`, then the
answer. Qwen3-Next-80B-Instruct does not think; these options do nothing there.

| flag | meaning |
|---|---|
| `--thinking off` / `low` / `high` / `max` / `model` | `low` is the default for chat, run and serve. `on` selects low. `model` keeps the model's own default (Qwen4: high, Qwen3.8: its maximum) |
| `--thinking-budget N` | close the thinking after N tokens; the model is told to stop thinking and answers |
| `--thinking-time S` | the same after S seconds: useful when the model writes 1-2 tokens per second |
| `--hide-thinking` | `run` or interactive chat: hide the reasoning text |

Chat streams both reasoning and answers by default, including with standalone tools. Use `/thinking hide` to hide reasoning or `/thinking show` to display it again (this selects low if reasoning was off). Run prints reasoning on standard error. In interactive chat,
`/thinking off` (or `low`, `high`, `max`, `model`) changes the level for the next answers. With `--max-tokens` of 1024 or
more and no budget, at least a quarter of it (at least 512 tokens) is kept for the answer.

Changing the level in the middle of a chat makes the model read the conversation again (the level is written at the
start of the prompt). When the budget is about to run into `--max-tokens`, only the closing tag is added. Without
thinking, and when you give no sampling options, a reasoning model uses Qwen's recommended no-thinking sampling
(temperature 0.7, top-p 0.8, top-k 20). The server keeps the previous conversation's tokens, thinking included: a
client that sends back the conversation plus one new message does not make the model read it all again.

On a slow machine thinking is the expensive part: at 1.6 tokens/s, 1,000 tokens of reasoning take about ten minutes.
`--thinking off` or a time budget keeps answers fast.

Use `lowen doctor --model DIR --disk-test` to sample about 64 MB. GSQ reads the main GGUF in 1 MiB blocks and reports the measurement directly. Packed expert models cache the result in `~/.lowen/hw.json`. The predicted speed in `doctor` is an estimate calibrated on one PC.

### Server

`lowen serve` speaks two APIs on one port (default 8000, this computer only):

| API | Endpoints | Clients |
|---|---|---|
| OpenAI | `GET /v1/models`, `POST /v1/chat/completions` | OpenAI SDKs, OpenCode, Cline, Continue, Aider, Open WebUI, ... |
| Anthropic | `POST /v1/messages`, `POST /v1/messages/count_tokens` | Anthropic SDKs, Claude Code |

```
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" ^
  -d "{\"messages\": [{\"role\": \"user\", \"content\": \"Hi\"}], \"stream\": true}"
```

Base URL `http://127.0.0.1:8000/v1` (OpenAI) or `http://127.0.0.1:8000` (Anthropic), any API key, any model name.

**OpenAI fields.** `messages` (text; roles system, developer, user, assistant, tool), `tools` (also the older
`functions`), `tool_choice` (`auto`, `none`, `required`, or a named function: the answer is then started with that call),
assistant `tool_calls` and `tool` results, `max_tokens` / `max_completion_tokens` (cut to what is left of the context:
the answer ends with `length`), `temperature`, `top_p`, `top_k`, `seed`, `stop`, `stream`,
`stream_options.include_usage`. Tool calls come back in `message.tool_calls` (streaming: `delta.tool_calls`) with
`finish_reason: "tool_calls"`. `response_format` json_object / json_schema is asked of the model in the prompt, not
enforced. Penalties are accepted and ignored. By default the server replaces images and documents with a note.
Use [`lowen serve --vision FILE`](IMAGES.md) to read JPEG and PNG attachments with Qwen4's mmproj GGUF.
The server refuses `n` > 1, `logprobs` and `logit_bias`.

**Anthropic fields.** `system`, `messages` with text, `tool_use`, `tool_result` and `thinking` blocks, `tools`
(custom tools; server tools such as web search are left out), `tool_choice` (`auto`, `any`, `tool`, `none`),
`max_tokens`, `stop_sequences`, `temperature`, `top_p`, `top_k`, `thinking`, `stream`. Streaming sends the standard
events (`message_start`, `content_block_start` / `_delta` / `_stop`, `message_delta`, `message_stop`, `ping`).

**Thinking.** `reasoning_effort` (`none`, `low`, `medium`, `high`, `xhigh`), `chat_template_kwargs.enable_thinking`,
`think` (true/false), `reasoning_budget_tokens` (also `thinking_budget`, `thinking_budget_tokens`,
`thinking_token_budget`) and `reasoning_time_s`. The reasoning comes back in `message.reasoning_content` (streaming:
`delta.reasoning_content`; Anthropic: `thinking` blocks), separate from the answer. Defaults come from `--thinking`.

**Tool calls, how.** The tools go into the model's own chat template; the model writes its calls in its own format
(Qwen3: JSON in `<tool_call>` tags; Qwen3.8 and Qwen4: `<function=...>` blocks) and the server turns them into the
API's form, also while streaming. A call that does not parse is returned as text, so nothing is lost.

**Long agent sessions.** Each request is matched against what the engine already holds, and only the new part is read:
- Qwen3-MoE (30B) rewinds to the first token that differs.
- Qwen3-Next (80B) cannot rewind its recurrent layers, so the server keeps a copy of their state just before the last
  token of the last two prompts (about 80 MB each) and restarts from there when the next request begins the same way.
- The prompt is kept stable for this: the tool list keeps the order it first had, system messages after the first
  become user messages in place, and Claude Code's per-request billing line is pinned.
- A long first message (2,048 tokens or more: an agent's instructions and tool list) is read once and its result kept
  on disk, in `~/.lowen/prompts/` (the 4 most recently used; about 25 KB per token on the 80B, 100 KB on the 30B).
  A later session, or the server after a restart, that starts with exactly the same message loads it instead of
  reading it again. The model and settings that affect the saved state must match. Switching
  `--prefetch-history` on or off preserves reuse because it only changes read scheduling.
  The files hold the prompt's tokens, so they
  are as private as the prompt; delete the folder to remove them, or set `LOWEN_PROMPT_STORE=0` to turn it off.
- The server holds one conversation at a time. A request with a different start in between (an app's side request
  for a title or a summary, another client) replaces it, and the next turn of the first conversation is read again
  from the start. Turn such side requests off where the app allows it (Claude Code:
  `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`).

`usage.prompt_tokens_details.cached_tokens` (Anthropic: `cache_read_input_tokens`) says how many tokens were reused.

- One answer is generated at a time. Up to 8 more requests wait; beyond that the server answers 503. A client that
  disconnects stops its answer. While a prompt is read, the stream sends keep-alive comments (`ping` events).
- Limits: 32 MiB per request; the prompt must fit `--max-ctx`.
- It listens on this computer only. There is **no password and no encryption**: with `--host 0.0.0.0`, anyone who can
  reach the machine can use the model. Requests must then address the machine by IP address or by its own name
  (`localhost` and `host.docker.internal` are always accepted).

### Server speed

Run `lowen serve -v --model ~/models/Qwen4-35B-A3B-GSQ` to print rates to stderr. The server reports cumulative averages about every two seconds when progress is available and at each phase end. These lines contain only counters, timings and stop reasons. API responses stay the same. `-q` suppresses these lines even with `-v`.

- `[prefill]` shows how fast Lowen reads new prompt tokens. Reused tokens are listed separately. On MLX, a `~` marks an estimate within a large batch based on the fraction of layers processed. The final rate uses actual new token counts and elapsed time from the end of prefix lookup through the first token selection.
- `[generation]` shows how fast Lowen produces tokens after the first one. The count includes the first token and thinking tokens, and excludes forced wrap-up text. With fewer than two sampled tokens, the rate is `n/a`. Slow streaming clients can affect elapsed time.

### Coding agents

After installing the CLI, start the server in Terminal. For the standard Mac model folder, run
`lowen serve --model ~/models/Qwen4-35B-A3B-GSQ`. Substitute your model directory if different.
Leave the server running and set your agent’s context length to the displayed `max_ctx` value. The first request of a session reads the agent's whole instructions and tool list (10,000 to
30,000 tokens), which takes a long time on a model larger than memory; later turns read only what is new. Set long
timeouts.

**OpenCode** (`~/.config/opencode/opencode.json`):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "lowen": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Lowen",
      "options": { "baseURL": "http://127.0.0.1:8000/v1", "apiKey": "local", "timeout": 3600000 },
      "models": { "local": { "name": "Lowen", "limit": { "context": 32768, "output": 4096 } } }
    }
  }
}
```

Then pick `lowen/local` with `/models`.

**Pi coding agent** can connect through [a custom provider](https://docs.pi.dev/latest/models-configuration). Merge the following entry into the providers in your Pi models configuration. Use the context length printed by Lowen. This example assumes 16,384 tokens. It is a configuration example, pending a live Pi session.

```json
{
  "providers": {
    "lowen": {
      "baseUrl": "http://127.0.0.1:8000/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "models": [{"id": "local", "name": "Lowen", "contextWindow": 16384, "maxTokens": 2048}]
    }
  }
}
```

The connected client manages its own tools and permissions. Lowen runs the selected local model. Client compatibility depends on the protocol features each version uses.

**Claude Code** (a separate shell, so your normal `claude` is untouched):

```
ANTHROPIC_BASE_URL=http://127.0.0.1:8000 ANTHROPIC_AUTH_TOKEN=local ANTHROPIC_MODEL=local ANTHROPIC_DEFAULT_HAIKU_MODEL=local ANTHROPIC_DEFAULT_SONNET_MODEL=local ANTHROPIC_DEFAULT_OPUS_MODEL=local CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 API_TIMEOUT_MS=3600000 CLAUDE_STREAM_IDLE_TIMEOUT_MS=3600000 CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768 CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096 claude
```

(PowerShell: set each with `$env:NAME = "value"` first.) `CLAUDE_CODE_MAX_CONTEXT_TOKENS` must equal the server's
`max_ctx`; without it Claude Code assumes 200,000 and does not compact in time. `CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096`
is needed too: Claude Code otherwise asks for 32,000 answer tokens, which with its prompt does not fit in 32K, so it
summarizes the conversation after the first tool (minutes lost, worse answers; measured on the Mac: 1,260 s and a wrong
answer before, 453 s and a right one after). Claude Code's own prompt is about 13,000
to 25,000 tokens with its tools, so start the server with `--max-ctx 32768`. On an 8 GB Mac with the 30B that needs
`--ram-gb 1.0` (the longer context takes memory from the expert cache, so answers come at about 2 tokens/s instead of 3).

Measured first turns (the instructions read once; later turns read only what is new):

| Machine | Model | Prompt | Reading speed | First answer after |
|---|---|---|---|---|
| MacBook Air M2, 8 GB | Qwen3-30B, `--max-ctx 32768 --ram-gb 1.0` | Claude Code, 13,370 tokens | 40 tokens/s | 5 min 53 s; the next turns 1-8 s |
| same, new session after a server restart | same | the same 13,370, of which 9,273 loaded from disk | | 2 min 16 s |
| PC, 8 GB total (RTX 4060 + SATA SSD) | Qwen3-Next-80B, default (light reading, E59) | 2,876 tokens | 8.7 tokens/s | 5 min 31 s |
| same | same, `--prefill-tau 0` (exact reading) | 2,876 tokens | 2.4 tokens/s | 20 min |
| same, a new session after a restart, first message saved on disk | same, exact reading | 3,023 tokens, 3,005 from disk | | 16 s instead of 28 min, same answer |

On the PC with the 80B at 8 GB, a 20,000-token agent prompt therefore takes about 40 minutes before the first answer;
with more memory it is faster.

**OpenAI Codex CLI** speaks the Responses API (`POST /v1/responses`). Add to `~/.codex/config.toml`, then run `codex`
(remove the first three lines to go back to OpenAI):

```toml
model = "local"
model_provider = "lowen"
model_context_window = 32768          # the server's max_ctx

[model_providers.lowen]
name = "Lowen"
base_url = "http://127.0.0.1:8000/v1"
wire_api = "responses"
stream_idle_timeout_ms = 3600000      # the first turn reads Codex's whole prompt: minutes
```

The server keeps no responses: Codex sends the whole conversation every turn (`store = false`, its default), and
`previous_response_id` is answered with a 400. Codex's `apply_patch` (a freeform tool) and `local_shell` reach the model
as ordinary function tools and come back as Codex's own call items. OpenAI's hosted tools (web search, file search,
image generation) are left out. Image attachments require [`--vision FILE`](IMAGES.md).

**Cline, Continue, Aider, Zed and others**: choose the "OpenAI compatible" provider, base URL
`http://127.0.0.1:8000/v1`, any key, model `local`, context as printed by the server.

### Let your everyday AI delegate to the big model (MCP)

Your agent app (Claude Code, OpenCode, Cline, ...) keeps running a small, fast local model (from Strata, Ollama, LM Studio).
When a task is too hard for it, it hands the task to the big model in Lowen and goes on working; you confirm each
hand-off in the app. External clients have their own network and privacy settings.

1. On the machine with the most memory, start the big model (it also runs delegated tasks between chats):
   ```
   lowen serve --model Qwen3-Next-80B-A3B-Instruct-4bit
   ```
   From another machine of yours: add `--host 0.0.0.0 --api-key <a long secret>` (see below).
2. In the agent app, add Lowen's MCP server. Claude Code:
   ```
   claude mcp add lowen -- lowen mcp
   claude mcp add lowen -- lowen mcp --url http://<pc>:8000 --api-key <secret>    # big model on another machine
   ```
   Other apps: an MCP server of type stdio with the command `lowen mcp` (same options).
3. Optional but useful: copy `integrations/skills/delegate-to-lowen` into the app's skills folder (Claude Code:
   `~/.claude/skills/`). It tells the small model when delegating is worth it and how to write a task the big model can
   do on its own.

The agent gets three tools: `delegate_task` (task text and file paths; the files are read on the agent's machine and sent
to the server), `task_status` and `task_result`. Tasks are queued and run one at a time; `lowen job list` on the
server machine shows them too.

### Hand a task to the big model (job queue)

For work that can wait (a review, an analysis, a long answer), queue it and let the big model work while you do something else,
for example overnight. Files are included as text:

```
lowen job add "Review this code: bugs, risks, what you would change" -f src/app.py -f src/db.py
lowen job add "Summarise the open questions in these notes" -f notes.md -o answer.md
lowen job run --model Qwen3-Next-80B-A3B-Instruct-4bit
lowen job list
```

If a task fails, the queue continues and the command exits with status 1.

`job run` loads the model once and answers every queued task, each into its own file (shown by `job list`); Ctrl-C stops it and
the current task stays queued. The jobs live in `~/.lowen/jobs` (or `$LOWEN_HOME/jobs`).

### The big model on one machine, used from another

The idea: your second computer keeps its fast everyday model, and sends the hard tasks to the machine that runs the big one
(for example the 80B on the PC, used from the Mac). On the machine with the big model:

```
lowen serve --model Qwen3-Next-80B-A3B-Instruct-4bit --host 0.0.0.0 --api-key <a long secret>
```

On the other machine, point the app at `http://<that machine's name or IP>:8000/v1` with the same key (OpenAI apps: the API key
field; Claude Code: `ANTHROPIC_BASE_URL=http://<pc>:8000` and `ANTHROPIC_API_KEY=<key>`). Without `--api-key` anyone on the
network could use the model. The connection is not encrypted: use it on your own network, or through a VPN when away.

## Problems

- **"VRAM: ... GPU busy?"** Close programs that use the GPU, or lower `--max-ctx`.
- **Out of memory while running.** Pass a smaller `--vram-gb` or `--ram-gb` than `doctor` shows.
- **"in the middle of a format conversion".** Finish it with the command shown (`python -m lowen.planes DIR`).
- **One-line errors.** Set the environment variable `LOWEN_DEBUG=1` to see the full traceback.
- **"MSVC not found".** Install Visual Studio Build Tools with the C++ workload.

Tests (no GPU or model needed): `python -m unittest tests.test_cli`
