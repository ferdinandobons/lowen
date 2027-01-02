# Images (community addition, experimental)

`lowen serve` can read the images attached to a request with Qwen4-35B-A3B's own vision tower. It is **off by default**:
without `--eyes`, an image is replaced by a note, as in v0.5.1.

This is a contribution based on Lowen v0.5.1. It was built and tested on one Mac (M4 Pro, 24 GB), with the help of Claude,
an AI assistant. Take it, change it, or use parts of it: same MIT license as Lowen.

## Try it

You need an Apple Silicon Mac and the Qwen4-35B-A3B GSQ model set up as in [MAC_QUICKSTART.md](MAC_QUICKSTART.md).

1. Install from this branch: `sh scripts/install.sh`. It adds one dependency, Pillow.
2. Download the vision file (0.9 GB) from the repository of the model's weights:

   ```sh
   curl -L -o ~/models/mmproj-Qwen4-35B-A3B-BF16.gguf \
     https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf
   ```

3. Start the server with it:

   ```sh
   lowen serve --model ~/models/Qwen4-35B-A3B-GSQ --thinking low --eyes ~/models/mmproj-Qwen4-35B-A3B-BF16.gguf
   ```

4. Ask about a picture:

   ```sh
   python3 - photo.jpg <<'PY'
   import base64, json, sys, urllib.request
   picture = "data:image/jpeg;base64," + base64.b64encode(open(sys.argv[1], "rb").read()).decode()
   content = [dict(type="image_url", image_url=dict(url=picture)), dict(type="text", text="What is written here?")]
   body = json.dumps(dict(model="local", messages=[dict(role="user", content=content)])).encode()
   r = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", body, {"Content-Type": "application/json"})
   print(json.load(urllib.request.urlopen(r))["choices"][0]["message"]["content"])
   PY
   ```

**Keep thinking on** (`--thinking low` is enough). See the limits below.

## What is accepted

- JPEG and PNG inside the request: `data:` URLs (OpenAI chat and Responses) and base64 sources (Anthropic). Web addresses and
  file paths are refused, and nothing is opened.
- Images in user messages and tool results, up to 4 per conversation (`--max-images`), 12 MB and 16 million pixels each.
  A whole request is at most 32 MiB, as before: about 24 MB of images.
- `--image-tokens` and `--image-min-tokens` set how finely an image is read. `--image-room-gb` sets how much expert cache is
  lent while it is read.
- The chat and the Mac app are not changed: this is for the server only.

## Measured

One Mac (M4 Pro, 24 GB, macOS), Qwen4-35B-A3B GSQ IQ3_XXS, `--budget-gb 6`, temperature 0, one run. 50 mixed requests to a
running server: text, images made for the test, follow-up questions, two images at once, cancelled and invalid requests.

| | Result |
|---|---|
| Image questions answered correctly, thinking low | 22 of 22 |
| The same questions with thinking off (earlier build of the same code) | 20 of 22 |
| Text-only answers identical to v0.5.1 | 12 of 12 |
| Invalid images refused with a reason | 12 of 12 |
| Image questions asked again alone: same answer as in the mix | 21 of 22; the other was an empty answer, fixed since (see below) |
| Peak memory of the process | 5.6 GB (text only, v0.5.1: 5.1 GB) |
| Time for one image question asked alone, thinking low | about 8 to 20 s |

The automated tests use a tiny random model and do not need the real one: `.venv/bin/python -m unittest tests.test_vision
tests.test_vision_positions tests.test_vision_session tests.test_vision_reuse tests.test_vision_serve`. The comparisons with
transformers (`tests.test_qwen4_vision_equivalence` and part of `tests.test_vision`) need torch and a recent transformers,
and are skipped without them.

The empty answer: the model wrote its answer as its thinking, then ended its turn, so the client received no text. The
thinking is now closed in its place and the model answers. With the same change in the build I use every day, the same
request gave the right answer two times out of two. The table above was measured before this change, which also applies to
text requests.

## Known limits

- **With thinking off, the model sometimes answers by habit instead of reading.** Asked which day is written on an image of
  the word SAMEDI, it answered "Lundi". llama.cpp makes the same kind of mistake with the same weights. With thinking set to
  low, nine images of this kind out of nine were right.
- **Needles on analog dials are often misread.** Do not rely on it for gauges.
- **An answer can be wrong and sound sure.** Check what matters.
- Long agent prompts with images have not been measured.
- Tested on one Mac only. Results from others are welcome.

## How it works

| File | Role |
|---|---|
| `lowen/vision.py` | Prepares the image and runs the vision tower, its weights read from disk layer by layer |
| `lowen/vision_positions.py` | Three-axis positions of image tokens, in attention and in the QSA selector |
| `lowen/vision_prompt.py` | Puts the image into the prompt on the normal generation path |
| `lowen/vision_memory.py` | Makes sure one image is never taken for another when earlier work is reused |
| `lowen/vision_server.py` | Accepts, checks and refuses the images of a request |
