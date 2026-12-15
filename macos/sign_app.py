"""Sign bundled native code inside out, then sign the launcher bundle."""
from pathlib import Path
import subprocess
import sys

# Mach-O 32/64 and universal binaries in either byte order.
UNIVERSAL = {bytes.fromhex(m) for m in ("cafebabe", "cafebabf", "bebafeca", "bfbafeca")}
MAGIC = UNIVERSAL | {bytes.fromhex(m) for m in ("feedface", "feedfacf", "cefaedfe", "cffaedfe")}


def native_files(root):
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        with path.open("rb") as stream:
            if stream.read(4) in MAGIC:
                yield path


def compact(path):
    """Keep arm64 and external symbols on the private staging copy only."""
    with path.open("rb") as stream:
        universal = stream.read(4) in UNIVERSAL
    if universal:
        subprocess.run(["lipo", path, "-thin", "arm64", "-output", path], check=True)
    # The next step always replaces the vendor signature on this copy.
    subprocess.run(["strip", "-S", "-x", "-no_code_signature_warning", path], check=True)


def sign(app, identity):
    args = ["codesign", "--force", "--sign", identity]
    if identity != "-":
        args.extend(["--options", "runtime", "--timestamp"])
    native = list(native_files(app / "Contents/Resources/engine"))
    if not any(path.name == "python" for path in native):
        sys.exit("Missing embedded Python binary")
    for path in native:
        compact(path)
        subprocess.run([*args, path], check=True)
    subprocess.run([*args, app], check=True)
    subprocess.run(["codesign", "--verify", "--deep", "--strict", app], check=True)
    print(f"Signed {len(native)} embedded binaries and the app")


if __name__ == "__main__":
    sign(Path(sys.argv[1]), sys.argv[2])
