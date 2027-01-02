"""Interactive first-run setup for the default Mac GSQ model. Never downloads unattended."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / ".venv/bin/lowen"
MODEL = "Qwen4-35B-A3B-GSQ"
MAIN = MODEL + "-RCO-IQ3_XXS"
TABLE = "Qwen4-35B-A3B-ngram"
REPO = "ISTA-DASLab/" + MODEL + "-RCO-GGUF"
METADATA = "mlx-community/Qwen4-35B-A3B-4bit-text"
WEIGHTS = Path(MAIN + "-partial") / (MAIN + "-00001-of-00002.gguf")
NGRAM = Path(TABLE) / "ngram" / (TABLE + "-Q8_0.gguf")
PARTS = (
    ("Experts", WEIGHTS, r"^blk\.([0-9]|[1-3][0-9])\.ffn_(gate|up|down)_exps\.weight$"),
    ("Other model weights", WEIGHTS, r"^(?!blk\.40\.)(?!.*_exps\.weight$)"),
    ("Q8_0 n-gram table", NGRAM, "per_layer_token_embd"),
)
LAUNCHER = os.environ.get("LOWEN_LAUNCHER") == "1"
RESUME = ("Return to Lowen and choose Set Up Model again." if LAUNCHER else
          "Run sh scripts/install.sh model from the project folder to continue.")


# Positional filenames work across hf versions. With some parsers a single
# --include followed by several globs silently drops the first glob.
METADATA_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                  "generation_config.json", "merges.txt", "vocab.json")


def valid_metadata(path):
    if not path.is_file() or not path.stat().st_size:
        return False
    try:
        if path.suffix != ".json":
            return bool(path.read_text(encoding="utf-8").strip())
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return False
    if not isinstance(data, dict) or not data:
        return False
    if path.name == "config.json":
        return data.get("model_type") == "qwen4_moe"
    if path.name == "tokenizer.json":
        return isinstance(data.get("model"), dict) and bool(data["model"])
    return True


def fetch_metadata(base, staged):
    """Retry once, bypassing a stale Hub cache for missing or damaged files."""
    names = METADATA_FILES
    for attempt in range(2):
        if shutil.disk_usage(base).free < 3_100_000_000:
            raise OSError("Free more disk space for the tokenizer and the 3 GB reserve.")
        for path in (staged, staged / ".cache", *(staged / name for name in METADATA_FILES)):
            if path.is_symlink():
                raise OSError(f"Refusing to write through a link at {path}.")
        flags = ["--force-download"] if attempt else []
        try:
            subprocess.run([str(CLI.with_name("hf")), "download", METADATA, *names, *flags,
                            "--local-dir", str(staged)], check=True)
        except subprocess.CalledProcessError as exc:
            if exc.returncode < 0 or exc.returncode in (130, 143):
                raise
            if attempt:
                raise OSError(f"Could not download {', '.join(names)} from {METADATA}. "
                              "Check your connection and the hf error above.") from exc
            print("Metadata download failed. Retrying once.", flush=True)
            continue
        names = [name for name in METADATA_FILES if not valid_metadata(staged / name)]
        if not names:
            return
        message = f"Missing or invalid files from {METADATA}: {', '.join(names)}."
        if attempt:
            raise OSError(message)
        print(message + " Retrying once.", flush=True)


def download(base):
    # Fail early if the tokenizer is unavailable, before transferring 37 GB.
    base.mkdir(parents=True, exist_ok=True)
    staged = base / ("." + MODEL + ".setup")
    print("[1/4] Configuration and tokenizer", flush=True)
    fetch_metadata(base, staged)
    for i, (label, path, pattern) in enumerate(PARTS, 2):
        print(f"[{i}/4] {label}", flush=True)
        subprocess.run([sys.executable, str(ROOT / "bench/gguf_fetch.py"), REPO,
                        Path(*path.parts[1:]).as_posix(), str(base / path.parts[0]),
                        "--tensors", pattern, "--reserve-gb", "3"], check=True)
    manifest = {"gguf": str(Path("..") / WEIGHTS), "ngram_gguf": str(Path("..") / NGRAM)}
    target = staged / "gsq.json"
    if target.exists():
        if target.is_symlink() or json.loads(target.read_text()) != manifest:
            raise OSError(f"Existing configuration at {target} differs. Check it before continuing.")
    else:
        with tempfile.NamedTemporaryFile(mode="w", dir=staged) as f:
            json.dump(manifest, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
            os.link(f.name, target)  # Atomic and refuses to replace an existing configuration.
    if (base / MODEL).exists():
        raise OSError("The model folder now exists. Check its contents before continuing.")
    staged.rename(base / MODEL)


def verify_model(model):
    """Check layout and available GGUF ranges independently of current RAM pressure."""
    from lowen import generate
    if not (model / "gsq.json").is_file():
        raise ValueError("Select the Qwen4 GSQ folder containing gsq.json.")
    try:
        info = generate.check_model(model, "mlx")
    except generate.UserError as error:
        raise ValueError(str(error)) from error
    if info["problems"]:
        raise ValueError(" ".join(info["problems"]))
    cfg = info["cfg"]
    if (cfg.get("num_hidden_layers"), cfg.get("hidden_size"), cfg.get("num_experts")) != (40, 2048, 256):
        raise ValueError("Only Qwen4-35B-A3B GSQ is supported by this app.")
    if not (model / "tokenizer.json").is_file():
        raise ValueError("Missing tokenizer.json.")
    print("Model files verified.", flush=True)


def setup(approved=False, managed=False):
    base = Path.home() / "models"
    custom = os.environ.get("LOWEN_MODEL")
    if managed:
        if not approved:
            raise ValueError("Download approval required.")
        custom = None
        base = base / "Lowen" / "Qwen4-GSQ"
        if base.is_symlink() or base.parent.is_symlink() or not (base / ".managed").is_file():
            raise ValueError("Choose the app’s managed download folder.")
        for path in (base / WEIGHTS, base / NGRAM):
            if path.resolve() != base.resolve() / path.relative_to(base):
                raise ValueError("Unexpected link in the managed model folder.")
        import certifi
        os.environ["SSL_CERT_FILE"] = certifi.where()
    if custom == "":
        os.environ.pop("LOWEN_MODEL", None)
    model = Path(custom).expanduser() if custom else base / MODEL
    if custom or model.exists():
        if not (model / "config.json").is_file():
            raise OSError(f"Check {model}. No config.json found. Existing folders are preserved. "
                          "Check LOWEN_MODEL or see docs/MAC_QUICKSTART.md, step 2.")
    else:
        if not managed:
            subprocess.run([str(CLI), "doctor"], check=True)
        print(f"\nLowen needs a model. Default folder: {model}")
        print("Hugging Face · ISTA-DASLab Qwen4-35B-A3B GSQ IQ3_XXS (15.05 GB) "
              "+ Q8_0 n-gram table (21.76 GB) + mlx-community configuration (23 MB).")
        print("About 37 GB on disk. Existing files elsewhere? Set LOWEN_MODEL to their folder.")
        volume = base if base.is_dir() else base.parent
        credit = 0
        staged = base / ("." + MODEL + ".setup")
        if staged.is_symlink() or model.is_symlink():
            raise OSError("Check the model and staging folder links before downloading.")
        for path in (base / WEIGHTS, base / NGRAM):
            if path.is_symlink() or Path(str(path) + ".ranges.json").is_symlink():
                raise OSError(f"Check the model file links at {path} before downloading.")
            if path.is_file():
                if not Path(str(path) + ".ranges.json").is_file():
                    raise OSError(f"Found {path} without a download manifest. See docs/MAC_QUICKSTART.md.")
                info = path.stat()
                credit += min(getattr(info, "st_blocks", 0) * 512, info.st_size)
        free = shutil.disk_usage(volume).free
        needed = max(3_100_000_000, 40_000_000_000 - credit)
        print(f"{free / 1e9:.1f} GB free. Allow {needed / 1e9:.1f} GB including a 3 GB reserve.")
        if not CLI.with_name("hf").is_file():
            raise OSError("The hf command is missing. Run sh scripts/install.sh to repair the installation.")
        if not approved and not (sys.stdin.isatty() and sys.stdout.isatty()):
            print("Model setup skipped in noninteractive mode. " + RESUME)
            return
        if free < needed:
            if approved:
                raise OSError("Insufficient disk space. No model downloaded.")
            print("Insufficient disk space. No model downloaded. " + RESUME)
            return
        if not approved:
            try:
                answer = input("Download or resume all model files now? [y/N] ")
            except EOFError:
                answer = ""
            if answer.strip().lower() not in ("y", "yes"):
                print("Model setup skipped. " + RESUME)
                return
        download(base)
    print(f"Checking model files in {model} ...", flush=True)
    if managed:
        return verify_model(model)
    subprocess.run([str(CLI), "doctor", "--model", str(model), "--disk-test"], check=True)
    if LAUNCHER:
        print("\nReturn to Lowen and choose Open Chat.")
        return
    print("\nOpen a new Terminal window and type lowen.")
    print("Chat can search the web automatically. For private prompts use lowen --offline")


if __name__ == "__main__":
    try:
        import argparse
        parser = argparse.ArgumentParser(allow_abbrev=False)
        parser.add_argument("--download-model", action="store_true")
        parser.add_argument("--managed", action="store_true", help=argparse.SUPPRESS)
        parser.add_argument("--verify-model", type=Path, help=argparse.SUPPRESS)
        args = parser.parse_args()
        if args.verify_model:
            verify_model(args.verify_model)
        else:
            setup(approved=args.download_model, managed=args.managed)
    except KeyboardInterrupt:
        sys.exit("Setup interrupted. " + RESUME)
    except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError) as exc:
        sys.exit(f"Setup stopped: {exc}\n{RESUME}")
