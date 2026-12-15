# Check your Mac and optionally share a result

With an installed Qwen4-35B-A3B GSQ model, run this local check from Terminal.

```sh
lowen benchmark
```

The check loads the model and runs a short built-in code sequence. It uses no chat history, file tools or web tools. It shows a summary in the Mac terminal. Use `lowen benchmark --json` or redirect output to a file for a JSON report. Nothing is uploaded. You can run Lowen without contributing any results.

- For a model stored elsewhere, add `--model "/path/to/model-folder"`.
- To keep a copy, add `--save my-result.json`. Choose a new filename.
- To try a smaller estimated memory budget, add `--ram-budget-gb 4`. Close other model sessions first.

## Read the result

- `available_gb` estimates available system memory before loading. `ram_gib` is installed memory in binary units.
- `cache_gb` and `context` show the selected expert cache and token limit.
- `ttft_s` is time to first token after loading. `decode_tps` measures subsequent steps in a fixed 64-token sequence. Short checks and sustained benchmarks can give different speeds.
- `peak_mlx_gb` is the peak tracked by MLX. Activity Monitor includes other memory too.
- `swapout_mb` covers the whole Mac during the check. Other apps can contribute. A null value means the counter was unavailable.

## Share only if you choose

```sh
lowen benchmark --share
```

Review the report first. Press Enter to decline. Confirming opens a prefilled GitHub issue in your browser. The URL sends the report to GitHub and may remain in browser history. You decide whether to submit it there.

**Submitted issues are public and linked to your GitHub account.** The report contains the engine version, chip family, model label, memory figures, context and timing metrics. It excludes prompts, responses, local paths, application lists and device identifiers. GitHub Actions summarizes public reports for maintainer review. Sharing does not change your settings.

To contribute an existing report manually, open [a new issue](https://github.com/ferdinandobons/lowen/issues/new), begin the title with `[Benchmark] ` followed by your chip name, and paste only the JSON inside a single fenced code block marked `json`. Never paste a full diagnostic dump or terminal transcript.
