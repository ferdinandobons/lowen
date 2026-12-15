# Who Lowen is for

**Run large language models on Macs with limited RAM.**

Lowen is an open-source inference engine for Apple Silicon. We build it for people who want to run a language model locally and find that its weights take up more space than their Mac can spare in memory.

## Three ways to use the engine

Start in [Terminal](MAC_QUICKSTART.md) to try a model and check how it runs on your Mac.
If you already use a coding agent, [connect it to the local API](USAGE.md#coding-agents).
[Download Lowen for Mac](https://github.com/ferdinandobons/lowen/releases/latest/download/Lowen.dmg) for a native chat window.

Our development priority is running larger models within the memory your Mac can spare.
The command line and server work without the desktop app.

## What counts as limited RAM?

Our first priority is a Mac with **8 GB of unified memory**. A new Mac with **16 GB** can face the same problem when the model is larger than memory. That is the next configuration we want to validate.

The same constraint can arise on a larger Mac. If you have 32 GB and need most of it for your editor, browser and other apps, the relevant question is how much you can spare for inference. Today you can [set an estimated memory budget](MAC_QUICKSTART.md#can-i-use-a-16-gb-apple-silicon-mac). This setting guides the initial configuration. Actual memory use can vary.

## What you gain and what it costs

A mixture-of-experts model selects a subset of its components, called experts, for each token. Lowen keeps frequently used experts in memory and reads others from the SSD while the GPU works. With Qwen4 GSQ, it runs every selected expert and uses the published quantized weights without reducing their precision further.

This makes a larger model practical for some conversations. It also makes SSD speed important. Long prompts can take minutes to process. If fast replies matter more than running a particular model, a smaller model that fits in RAM may be a better choice.

## What we have measured

On one **8 GB M2 MacBook Air**, Qwen4-35B-A3B GSQ used **4.17 GB** of memory during generation (median over ten minutes). The model files, including the n-gram table, occupied **36.81 GB** on disk. Two fixed code runs with other apps closed measured **5.3 tokens/s** when rounded. Chat speed varies.

Across 1,000 MMLU questions, changing the expert cache size and enabling or disabling early reads left answers and probabilities identical in our tests. This comparison checks the effect of memory management within Lowen.

[See benchmark conditions and limitations](../README.md#results-in-detail) · [Run the benchmark](MAC_QUICKSTART.md#4-measure-the-speed-yourself-optional)

## How this guides development

1. **Protect the 8 GB experience.** Check speed, peak memory, swap activity and answer quality on the reference Mac before changing defaults. Keep installation and first use simple.
2. **Choose a starting configuration that fits.** The automatic Qwen4 GSQ plan checks installed and available memory at startup. It can reduce the cache and context or explain why there is too little room. [Check your Mac offline](BENCHMARK.md).
3. **Adapt as workloads change.** The [experimental adaptive cache](USAGE.md#adaptive-expert-cache-on-mac-experimental) can release memory under pressure and grow again during use. We still need full-session measurements before enabling it by default.
4. **Verify each new configuration.** Test with other apps open and closed. Publish results with the chip, RAM, model and workload so readers can judge whether they apply to their Mac.

[Get started](MAC_QUICKSTART.md) · [Explore the engineering](ENGINEERING.md)
