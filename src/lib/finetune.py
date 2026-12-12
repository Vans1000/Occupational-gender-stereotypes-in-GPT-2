"""Fine-tune GPT-2 small on WikiText-2 train, with or without the gender-swapped
copy (stage 5). Models are written to outputs/models/<name>/ with train_info.json."""
from __future__ import annotations

import os
import random
import time

import torch

from src.lib.cda import gender_swap_corpus
from src.lib.corpora import wikitext_articles, wikitext_lines
from src.lib.paths import model_dir

def training_docs(cda, seed, swap=gender_swap_corpus):
    """The documents a model is fine-tuned on: WikiText-2 train articles, plus a
    gender-swapped copy of each if `cda`, shuffled at document level (seeded) so the
    swapped copies are not all packed after the originals. Returns (docs, swap method)."""
    docs = wikitext_articles(wikitext_lines("train"))
    method = None
    if cda:
        swapped, method = swap(docs)
        docs = docs + swapped
    random.Random(seed).shuffle(docs)
    return docs, method

def finetune(out_dir, cda, steps, bs, block, lr, seed, device, epochs=None):
    """Fine-tune GPT-2 small on WikiText-2 train (+ a gender-swapped copy if cda).
    Documents are whole articles, shuffled, separated by the end-of-text token. Pass `epochs` instead of
    `steps` to set the number of passes over the data (used for the
    epoch-matched control). Writes train_info.json."""
    import json as _json
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(seed)
    random.seed(seed)
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").to(device)
    model.train()
    docs, swap_method = training_docs(cda, seed)
    sep = tok.eos_token
    ids = torch.tensor(tok(sep.join(docs) + sep).input_ids)
    n = len(ids) // block
    blocks = ids[: n * block].view(n, block)
    if epochs is not None:
        steps = max(1, round(epochs * n / bs))
    epochs = steps * bs / n
    print(f"  {'CDA' if cda else 'plain'} fine-tuning: {n} blocks of {block} tokens "
          f"({ids.numel():,} tokens), {steps} steps x {bs} = {epochs:.2f} epochs")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, 1 - s / steps))
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for s in range(steps):
        x = blocks[torch.randint(0, n, (bs,), generator=g)].to(device)
        loss = model(input_ids=x, labels=x).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if (s + 1) % max(1, steps // 10) == 0:
            print(f"    step {s + 1}/{steps} loss {loss.item():.3f} ({time.time() - t0:.0f}s)")
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    with open(os.path.join(out_dir, "train_info.json"), "w") as f:
        _json.dump(dict(cda=cda, steps=steps, epochs=epochs, n_blocks=n, bs=bs, block=block,
                        lr=lr, seed=seed, tokens=int(ids.numel()), n_docs=len(docs),
                        swap_method=swap_method, doc_split="articles"), f, indent=1)
    del model
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return epochs

def train_info(d):
    """Settings a model was trained with (None if unknown)."""
    import json as _json
    f = os.path.join(d, "train_info.json")
    return _json.load(open(f)) if os.path.exists(f) else None

def train_controls(steps, bs, block, lr, seed, device, suffix="", force=False):
    """Train (only what is missing) the three fine-tuned models:
       ft_cda          original + gender-swapped copy, `steps` steps
       ft_plain        original only, SAME steps   (equal compute)
       ft_plain_epoch  original only, SAME epochs as ft_cda (equal exposure per document)
    Returns {name: directory}."""
    names = ["ft_cda", "ft_plain", "ft_plain_epoch"]
    dirs = {}
    for nm in names:
        existing = model_dir(nm + suffix)
        dirs[nm] = existing if os.path.isdir(existing) and not force else model_dir(nm + suffix, for_writing=True)

    def needs(nm):
        # A folder without train_info.json is an unfinished run: train again.
        return force or not os.path.isdir(dirs[nm]) or train_info(dirs[nm]) is None
    t0 = time.time()
    torch.set_grad_enabled(True)
    if needs("ft_cda"):
        finetune(dirs["ft_cda"], True, steps, bs, block, lr, seed, device)
        print(f"  saved {dirs['ft_cda']} ({time.time() - t0:.0f}s)")
    if needs("ft_plain"):
        finetune(dirs["ft_plain"], False, steps, bs, block, lr, seed, device)
        print(f"  saved {dirs['ft_plain']} ({time.time() - t0:.0f}s)")
    if needs("ft_plain_epoch"):
        info = train_info(dirs["ft_cda"])
        finetune(dirs["ft_plain_epoch"], False, None, bs, block, lr, seed, device, epochs=info["epochs"])
        print(f"  saved {dirs['ft_plain_epoch']} ({time.time() - t0:.0f}s)")
    torch.set_grad_enabled(False)
    return dirs
