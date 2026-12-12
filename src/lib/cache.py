"""Disk cache for measurements of the UNEDITED model.

Every stage evaluates the original model as its 'none' row, on the same data:
the full WikiText-2 test set, WinoBias, StereoSet, CrowS-Pairs, LAMBADA. Those
numbers do not depend on the intervention, so they are computed once and
reused by every later call, in this run and in later runs.

A call is cached only when it has NO hooks and the model was loaded by name
from the Hugging Face hub (scoring.load_model sets `model.gbias_name`); models
loaded from a folder (fine-tuned models, Pythia checkpoints) are never cached,
because a folder can be retrained in place.

The key covers everything the result depends on: the function, model name,
device type, torch / transformer_lens / transformers versions, a hash of the
library code that computes it (scoring.py, measures.py, this file), and a hash
of the actual inputs (token tensors, sentence lists, batch size, token ids).
Change any of them and the value is recomputed.

  outputs/cache/unedited/<function>_<hash>.pkl     (safe to delete)
  GBIAS_NO_CACHE=1                                 bypass the cache entirely
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np

from src.lib.paths import CACHE

CACHE_DIR = os.path.join(CACHE, "unedited")
_CODE = ("scoring.py", "measures.py", "cache.py")
_announced = False


def _code_hash() -> str:
    h = hashlib.sha256()
    here = Path(__file__).resolve().parent
    for f in _CODE:
        h.update((here / f).read_bytes())
    return h.hexdigest()


def _versions() -> dict:
    from importlib import metadata
    out = {}
    for pkg in ("torch", "transformer_lens", "transformers"):
        try:
            out[pkg] = metadata.version(pkg)
        except Exception:  # noqa: BLE001
            out[pkg] = None
    return out


def fingerprint(x, h=None):
    """Feed a stable description of x into hash h. Tensors and arrays by their
    bytes, containers recursively; callables (n_tok) are derived from the
    model's tokenizer and are left out."""
    h = h or hashlib.sha256()
    try:
        import torch
        is_tensor = isinstance(x, torch.Tensor)
    except ImportError:
        is_tensor = False
    if is_tensor:
        a = x.detach().cpu().contiguous().numpy()
        h.update(f"T{a.dtype}{a.shape}".encode())
        h.update(a.tobytes())
    elif isinstance(x, np.ndarray):
        h.update(f"A{x.dtype}{x.shape}".encode())
        h.update(np.ascontiguousarray(x).tobytes())
    elif isinstance(x, (list, tuple)):
        h.update(f"L{len(x)}[".encode())
        for v in x:
            fingerprint(v, h)
        h.update(b"]")
    elif isinstance(x, dict):
        for k in sorted(x):
            h.update(repr(k).encode())
            fingerprint(x[k], h)
    elif callable(x):
        h.update(b"<callable>")
    else:
        h.update(repr(x).encode())
    return h


def unedited_cache(hooks_pos: int):
    """Decorator for fn(model, ..., hooks, ...) where `hooks` is positional
    argument number `hooks_pos` (counting model as 0)."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(model, *args, **kw):
            global _announced
            hooks = args[hooks_pos - 1] if len(args) >= hooks_pos else kw.get("hooks", ())
            name = getattr(model, "gbias_name", None)
            if hooks or name is None or os.environ.get("GBIAS_NO_CACHE"):
                return fn(model, *args, **kw)
            dev = next(model.parameters()).device.type
            meta = dict(fn=fn.__name__, model=name, device=dev, versions=_versions(), code=_code_hash())
            h = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
            fingerprint([a for i, a in enumerate(args) if i != hooks_pos - 1], h)
            fingerprint({k: v for k, v in kw.items() if k != "hooks"}, h)
            path = os.path.join(CACHE_DIR, f"{fn.__name__}_{h.hexdigest()[:20]}.pkl")
            if os.path.exists(path):
                if not _announced:
                    print(f"  (reusing unedited-model results from {CACHE_DIR}; GBIAS_NO_CACHE=1 to recompute)")
                    _announced = True
                with open(path, "rb") as f:
                    return pickle.load(f)
            out = fn(model, *args, **kw)
            os.makedirs(CACHE_DIR, exist_ok=True)
            with open(path + ".part", "wb") as f:
                pickle.dump(out, f)
            os.replace(path + ".part", path)
            return out
        return wrapper
    return deco
