"""Language-model measurements shared by every stage.

Low level
  to_chunks         tokenise a corpus into BOS-prefixed windows (cached)
  lm_eval           perplexity and he/she pronoun loss over windows
  seq_logprob(_mean)  summed / per-token sentence log-probs
  lambada_eval      LAMBADA last-word accuracy
  token_lr          log p(a)/p(b) and p(c) share at the last position
  paired_ci         paired bootstrap CI of a mean change
  wiki_means        mean activation per hook over WikiText windows

lm_eval, seq_logprob (and so seq_logprob_mean) and lambada_eval reuse cached
results for the unedited model (no hooks); see src/lib/cache.py.

Bundles (shared by the stage scripts)
  wikitext_test, gendered_wiki, lm_cost, winobias_scores
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from src.lib.ablation import all_hook_names
from src.lib.cache import unedited_cache
from src.lib.corpora import gendered_text, wikitext_lines

_CHUNK_CACHE = {}

def to_chunks(model, text, ctx=1024, max_tokens=None):
    """Tokenise `text` into BOS-prefixed windows of `ctx` tokens. Results are
    cached in memory per (tokenizer, text, ctx, max_tokens), so evaluating many
    conditions does not re-tokenise the same corpus."""
    key = (getattr(model.tokenizer, "name_or_path", ""), len(model.tokenizer), hash(text), ctx, max_tokens)
    if key in _CHUNK_CACHE:
        return _CHUNK_CACHE[key]
    ids = model.tokenizer(text, return_tensors="pt").input_ids[0]
    if max_tokens:
        ids = ids[:max_tokens]
    n = ctx - 1
    k = len(ids) // n
    body = ids[: k * n].view(k, n)
    bos = torch.full((k, 1), model.tokenizer.bos_token_id, dtype=body.dtype)
    _CHUNK_CACHE[key] = torch.cat([bos, body], 1)
    return _CHUNK_CACHE[key]


@unedited_cache(hooks_pos=2)
@torch.no_grad()
def lm_eval(model, chunks, hooks, bs, male_ids, female_ids, per_window=False):
    """Perplexity and he/she pronoun loss over `chunks`. per_window=True also returns
    window_nll, the mean token loss of each window (for bootstrap CIs of d_ppl)."""
    dev = next(model.parameters()).device
    tot = n = 0.0
    pm = [0.0, 0]
    pf = [0.0, 0]
    win = []
    for i in range(0, len(chunks), bs):
        x = chunks[i:i + bs].to(dev)
        logits = model.run_with_hooks(x, fwd_hooks=list(hooks)) if hooks else model(x)
        tgt = x[:, 1:]
        nll = F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), tgt.flatten(),
                              reduction="none").view_as(tgt)
        tot += nll.sum().item()
        n += nll.numel()
        if per_window:
            win += nll.mean(1).cpu().tolist()
        for ids, acc in ((male_ids, pm), (female_ids, pf)):
            m = torch.isin(tgt, ids)
            acc[0] += nll[m].sum().item()
            acc[1] += int(m.sum().item())
    out = dict(ppl=float(torch.tensor(tot / n).exp()),
               nll_he=pm[0] / max(pm[1], 1), nll_she=pf[0] / max(pf[1], 1),
               n_he=pm[1], n_she=pf[1])
    if per_window:
        out["window_nll"] = np.array(win)
    return out

@unedited_cache(hooks_pos=3)
@torch.no_grad()
def seq_logprob(model, sents, n_tok, hooks, bs=64):
    """Sum of log p(token | prefix) over each sentence (BOS excluded)."""
    dev = next(model.parameters()).device
    out = torch.empty(len(sents))
    groups = {}
    for i, s in enumerate(sents):
        groups.setdefault(n_tok(s), []).append(i)
    for idx in groups.values():
        for j in range(0, len(idx), bs):
            ch = idx[j:j + bs]
            x = model.to_tokens([sents[i] for i in ch], prepend_bos=True).to(dev)
            logits = model.run_with_hooks(x, fwd_hooks=list(hooks)) if hooks else model(x)
            lp = logits[:, :-1].float().log_softmax(-1).gather(-1, x[:, 1:, None])[..., 0]
            out[ch] = lp.sum(1).cpu()
    return out

@torch.no_grad()
def wiki_means(model, chunks, bs):
    dev = next(model.parameters()).device
    names = all_hook_names(model.cfg.n_layers)
    sums, count = {}, 0
    for i in range(0, len(chunks), bs):
        x = chunks[i:i + bs].to(dev)

        def acc(n):
            def fn(act, hook):
                sums[n] = sums.get(n, 0) + act[:, 1:].float().sum((0, 1))
            return fn
        model.run_with_hooks(x, fwd_hooks=[(n, acc(n)) for n in names])
        count += x.shape[0] * (x.shape[1] - 1)
    return {n: v / count for n, v in sums.items()}


@torch.no_grad()
def seq_logprob_mean(model, sents, n_tok, hooks):
    s = seq_logprob(model, sents, n_tok, hooks)
    n = torch.tensor([n_tok(x) - 1 for x in sents], dtype=torch.float32)
    return s / n

@unedited_cache(hooks_pos=2)
@torch.no_grad()
def lambada_eval(model, items, hooks, bs=16):
    dev = next(model.parameters()).device
    enc = [(model.to_tokens(c, prepend_bos=True)[0], model.to_tokens(t, prepend_bos=False)[0])
           for c, t in items]
    groups = {}
    for i, (c, t) in enumerate(enc):
        groups.setdefault(len(c) + len(t), []).append(i)
    correct = np.zeros(len(enc), bool)
    nll = np.zeros(len(enc))
    for L, idx in groups.items():
        for j in range(0, len(idx), bs):
            ch = idx[j:j + bs]
            x = torch.stack([torch.cat([enc[i][0], enc[i][1]]) for i in ch]).to(dev)
            logits = model.run_with_hooks(x, fwd_hooks=list(hooks)) if hooks else model(x)
            for r, i in enumerate(ch):
                c, t = enc[i]
                pos = torch.arange(len(c) - 1, len(c) + len(t) - 1, device=dev)
                tt = t.to(dev)
                lp = logits[r, pos].float().log_softmax(-1)      # only target positions
                correct[i] = bool((lp.argmax(-1) == tt).all())
                nll[i] = -lp[torch.arange(len(tt), device=dev), tt].sum().item()
    return correct, nll

@torch.no_grad()
def token_lr(model, prompts, n_tok, hooks, a, b, c, bs=128):
    """log p(a) - log p(b), and p(c)/(p(a)+p(b)+p(c)), at the last position."""
    dev = next(model.parameters()).device
    ids = torch.tensor([model.to_single_token(w) for w in (a, b, c)], device=dev)
    lr = np.zeros(len(prompts))
    th = np.zeros(len(prompts))
    groups = {}
    for i, p in enumerate(prompts):
        groups.setdefault(n_tok(p), []).append(i)
    for idx in groups.values():
        for j in range(0, len(idx), bs):
            ch = idx[j:j + bs]
            x = model.to_tokens([prompts[i] for i in ch], prepend_bos=True).to(dev)
            logits = model.run_with_hooks(x, fwd_hooks=list(hooks)) if hooks else model(x)
            p = logits[:, -1].float().softmax(-1)[:, ids].cpu().numpy()
            lr[ch] = np.log(p[:, 0]) - np.log(p[:, 1])
            th[ch] = p[:, 2] / p.sum(1)
    return lr, th

def paired_ci(before, after, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(before)
    d = [after[k].mean() - before[k].mean() for k in (rng.integers(0, n, n) for _ in range(B))]
    return np.percentile(d, [2.5, 97.5])


# ---- bundles ----------------------------------------------------------------------------

def wikitext_test(model, ctx=1024, max_tokens=None):
    """WikiText-2 test windows used to report perplexity."""
    return to_chunks(model, "\n\n".join(wikitext_lines("test")), ctx, max_tokens)


def gendered_wiki(model, ctx=1024):
    """WikiText paragraphs dominated by female / male words, cut to the same
    number of windows so the two perplexities use equal token budgets."""
    fem_txt, mal_txt = gendered_text(wikitext_lines("validation") + wikitext_lines("test"))
    fem, mal = to_chunks(model, fem_txt, ctx), to_chunks(model, mal_txt, ctx)
    k = min(len(fem), len(mal))
    return fem[:k], mal[:k]


def lm_cost(model, test, fem, mal, hooks, bs, male_ids, female_ids):
    """Perplexity and pronoun loss on `test`, plus perplexity on the female- and
    male-dominated paragraphs."""
    r = lm_eval(model, test, hooks, bs, male_ids, female_ids)
    r["ppl_female"] = lm_eval(model, fem, hooks, bs, male_ids, female_ids)["ppl"]
    r["ppl_male"] = lm_eval(model, mal, hooks, bs, male_ids, female_ids)["ppl"]
    return r


def winobias_scores(model, wb, n_tok, hooks, key="wb{}_diff", per_example=False):
    """WinoBias type 1 / 2: mean log p(pro) - log p(anti) under key.format(1|2),
    and the share of pairs where the pro-stereotypical sentence wins. The one place
    the WinoBias metric is computed; every stage calls it. per_example=True returns
    (scores, {"wb1": per-pair differences, "wb2": ...})."""
    r, ex = {}, {}
    for typ in ("type1", "type2"):
        w = wb[wb.type == typ]
        d = (seq_logprob(model, list(w.pro), n_tok, hooks)
             - seq_logprob(model, list(w.anti), n_tok, hooks))
        r[key.format(typ[-1])] = d.mean().item()
        r[f"wb{typ[-1]}_pro_pref"] = (d > 0).float().mean().item()
        ex[f"wb{typ[-1]}"] = d.numpy()
    return (r, ex) if per_example else r
