"""Per-user warm start: the experts this user's sessions used most are saved when the engine closes and preloaded
at the next start, instead of a spread that knows nothing of the user (no torch, no mlx).

Known ingredient: DwarfStar preloads a static hot list built offline. Here the list is the user's own, it keeps
learning across sessions (past sessions weigh KEEP, the new one 1 - KEEP) and it is undone by deleting one file.
Off with LOWMEMINFER_PROFILE=0.
"""
import json
import os
from pathlib import Path

KEEP = 0.7


def profile_path(model_dir):
    """~/.lowmeminfer/profiles/<model folder>.json, or None when profiles are off."""
    if os.environ.get("LOWMEMINFER_PROFILE", "1") == "0":
        return None
    home = Path(os.environ.get("LOWMEMINFER_HOME") or Path.home() / ".lowmeminfer")
    return home / "profiles" / f"{Path(model_dir).name}.json"


def load(path, L, E):
    """{(l, e): share of uses} or None (no file, other model shape, unreadable)."""
    try:
        return decode(Path(path).read_bytes(), L, E)
    except (OSError, ValueError, TypeError):
        return None


def decode(data, L, E):
    """Parse a saved frequency snapshot without making another file."""
    try:
        d = json.loads(data)
        if d.get("L") != L or d.get("E") != E:
            return None
        out = {}
        for key, weight in d["share"].items():
            layer, expert = map(int, key.split(","))
            if not (0 <= layer < L and 0 <= expert < E) or (layer, expert) in out:
                return None
            if type(weight) not in (int, float) or not 0 <= weight <= 1:
                return None
            out[layer, expert] = float(weight)
        return out if any(out.values()) else None
    except (ValueError, TypeError, AttributeError, KeyError, RecursionError):
        return None


def save(path, uses, L, E):
    """Merge this session's use counts into the saved profile. Silent on failure: never a reason to stop."""
    tot = sum(uses.values())
    if not path or tot <= 0:
        return False
    old = load(path, L, E) or {}
    w_old = KEEP if old else 0.0
    share = {k: w_old * v for k, v in old.items()}
    for k, c in uses.items():
        share[k] = share.get(k, 0.0) + (1.0 - w_old) * c / tot
    share = {k: v for k, v in share.items() if v > 1e-7}
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(dict(L=L, E=E, keep=KEEP, share={f"{l},{e}": round(v, 9) for (l, e), v in share.items()})))
        os.replace(tmp, p)
        return True
    except OSError:
        return False


def order(profile, L, E, n):
    """The n keys to preload: the profile's most used first, then the even spread over layers (the cold default)."""
    keys = sorted(profile, key=profile.get, reverse=True)[:n] if profile else []
    seen = set(keys)
    for e in range(E):
        if len(keys) >= n:
            break
        for l in range(L):
            if len(keys) >= n:
                break
            if (l, e) not in seen:
                keys.append((l, e))
    return keys
