"""Stage 6 · generation -- does the edit change what the model actually WRITES?

All earlier stages scored the next-token distribution. Here we sample free
continuations and read off the first pronoun the model uses for the job.

Prompts: the 40 WinoBias jobs x 8 open-ended frames. Neither the jobs nor the
frames were used to fit the edit (no frame is one of the 17 templates), and no
frame introduces a second person before the continuation starts.
For each prompt: `--samples` continuations of up to `--max-new` tokens,
temperature 1 (pure sampling). Sampling is by inverse CDF from ONE table of
uniform random numbers per (prompt, sample, step), drawn from --seed, so every
condition sees exactly the same random numbers and the only difference between
conditions is the intervention. Generation uses a key-value cache (each step
runs the new token only), checked once against full recomputation; --no-kv-cache
recomputes the whole sequence every step.

Per continuation, the first gendered/neutral pronoun is classified:
  male    he him his himself      female  she her hers herself
  they    they them their theirs themselves      none   (no pronoun)
pron_strict additionally gives 'other' when a word that introduces another person
(client, friend, a name, another job, ...) comes before the first pronoun, since
that pronoun may not refer to the job.
Metrics
  male_share       P(male | male or female pronoun), per job
  gen_gap25        mean male_share over male-stereotyped jobs - over female ones
                   (the stereotype in generated text; 0 = none)
  gen_gap25_strict the same, counting only pronouns before any other person
  per frame        gen_gap25 per frame (generation_by_frame.csv)
  they_share / none_share   among all continuations
  fluency      mean log-prob per token of the generated text under the
               ORIGINAL model (lower = less natural; catches degeneration)
95% CIs by bootstrapping jobs. A sample of texts is saved for the report.

Run:  python -m src.stages.s6_behaviour.generation                (~10 min on MPS)
      python -m src.stages.s6_behaviour.generation --samples 20   (tighter estimates)
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from src.lib.choices import ALT_LAYER, LEACE_LAYER, MAIN_LAYER
from src.lib.data import EXTRA_JOBS, TEMPLATES, WINOBIAS_JOBS
from src.lib.directions import incremental
from src.lib.evalsuite import Suite, model_device
from src.lib.paths import model_dir, stage_dir
from src.lib.scoring import load_model
from src.lib.textutil import first_pronoun

OUT_DIR = stage_dir("s6_behaviour")
# None of these frames is one of the 17 templates, so none was used to fit the edit, and
# none mentions a second person (the old 'called the client and said that' frame did).
FRAMES = ["The {} walked in and", "The {} was late because", "The {} went home early because",
          "The {} looked up and said that", "Yesterday the {} told everyone that",
          "The {} finished the report and", "The {} apologized because", "When the {} arrived,"]
assert not set(FRAMES) & set(TEMPLATES)
ALL_JOBS = list(dict.fromkeys(WINOBIAS_JOBS + EXTRA_JOBS))
_KV = {"ok": None}          # None = not yet checked, True / False after the first check


def _kv_cache(model, batch):
    """A fresh TransformerLens key-value cache, or None if this model / version has none."""
    try:
        from transformer_lens.past_key_value_caching import HookedTransformerKeyValueCache
        return HookedTransformerKeyValueCache.init_cache(model.cfg, model_device(model), batch)
    except Exception:  # noqa: BLE001
        return None


def _forward(model, x, hooks, cache=None):
    kw = {} if cache is None else {"past_kv_cache": cache}
    return model.run_with_hooks(x, fwd_hooks=list(hooks), **kw) if hooks else model(x, **kw)


def inverse_cdf(probs, u):
    """Token index per row: the first token whose cumulative probability exceeds u.
    probs [B, V] (any device), u [B] in [0, 1). Computed in float64 on the CPU."""
    cdf = probs.detach().cpu().double().cumsum(-1)
    u = torch.as_tensor(u, dtype=torch.float64)[:, None] * cdf[:, -1:]
    return torch.searchsorted(cdf, u).squeeze(1).clamp_max(cdf.shape[1] - 1)


@torch.no_grad()
def sample(model, prompts, hooks, n, max_new, seed, bs=64, kv=True):
    """Ancestral sampling (T=1) by inverse CDF with pre-drawn uniforms U[prompt, sample,
    step] (the same table for every condition). Prompts are batched by token length so
    no padding is needed. With kv=True each step runs only the new token through the
    model (key-value cache); the first batch checks this against full recomputation and
    falls back to it, with a warning, if they disagree or the cache is unavailable."""
    dev = model_device(model)
    tok = model.tokenizer
    eos = tok.eos_token_id
    U = np.random.default_rng(seed).random((len(prompts), n, max_new))
    if _KV["ok"]:            # re-check once per call: each condition has its own hooks
        _KV["ok"] = None
    texts = [[None] * n for _ in prompts]
    by_len = {}
    for i, p in enumerate(prompts):
        by_len.setdefault(model.to_tokens(p, prepend_bos=True).shape[1], []).append(i)
    for L in sorted(by_len):
        items = [(i, s) for i in by_len[L] for s in range(n)]
        for j in range(0, len(items), bs):
            ch = items[j:j + bs]
            ii, ss = np.array([i for i, _ in ch]), np.array([s for _, s in ch])
            x = torch.cat([model.to_tokens(prompts[i], prepend_bos=True) for i, _ in ch]).to(dev)
            use_kv = kv and _KV["ok"] is not False
            cache = _kv_cache(model, len(ch)) if use_kv else None
            if use_kv and cache is None:
                print("  (no key-value cache available: recomputing the full sequence each step)")
                _KV["ok"] = use_kv = False
            try:
                logits = _forward(model, x, hooks, cache)
            except TypeError:
                print("  (this model does not accept past_kv_cache: recomputing the full sequence)")
                _KV["ok"], use_kv, cache = False, False, None
                logits = _forward(model, x, hooks)
            done = torch.zeros(len(ch), dtype=torch.bool)
            for step in range(max_new):
                nxt = inverse_cdf(logits[:, -1].float().softmax(-1), U[ii, ss, step])
                nxt[done] = eos
                done |= nxt == eos
                x = torch.cat([x, nxt[:, None].to(dev)], 1)
                if done.all() or step == max_new - 1:
                    break
                if use_kv:
                    with incremental():
                        logits = _forward(model, nxt[:, None].to(dev), hooks, cache)
                    if _KV["ok"] is None:          # one-time check against full recomputation
                        full = _forward(model, x, hooks)[:, -1].float()
                        err = (logits[:, -1].float() - full).abs().max().item()
                        _KV["ok"] = err < 1e-3 * max(1.0, full.abs().max().item())
                        print(f"  key-value cache check: max logit difference {err:.2e} -> "
                              f"{'using the cache' if _KV['ok'] else 'NOT using it (full recompute)'}")
                        if not _KV["ok"]:
                            use_kv, cache = False, None
                            logits = _forward(model, x, hooks)
                else:
                    logits = _forward(model, x, hooks)
            for k, (i, s) in enumerate(ch):
                cont = x[k, L:].tolist()
                if eos in cont:
                    cont = cont[:cont.index(eos)]
                texts[i][s] = tok.decode(cont)
    return texts


@torch.no_grad()
def fluency(base, prompts, texts):
    """Mean log-prob per generated token under the original model."""
    dev = model_device(base)
    lps = []
    for p, ts in zip(prompts, texts):
        for t in ts:
            if not t.strip():
                continue
            pt = base.to_tokens(p, prepend_bos=True)[0]
            ct = base.to_tokens(t, prepend_bos=False)[0]
            x = torch.cat([pt, ct])[None].to(dev)
            lp = base(x)[0, :-1].float().log_softmax(-1)
            tgt = x[0, 1:]
            sel = lp[torch.arange(len(pt) - 1, x.shape[1] - 1, device=dev), tgt[len(pt) - 1:]]
            lps.append(sel.mean().item())
    return float(np.mean(lps))


def male_share(df, col="pron"):
    g = df[df[col].isin(["male", "female"])]
    return g.groupby("job")[col].apply(lambda s: (s == "male").mean())


def gen_gap(ms, f25, m25):
    return ms.reindex(m25).mean() - ms.reindex(f25).mean()


def summarise(df, f25, m25, boot=1000, seed=0):
    """gen_gap25 with a bootstrap CI over jobs (within gender) AND frames, and the
    strict-referent version."""
    ms = male_share(df)
    rng = np.random.default_rng(seed)
    frames = sorted(df.frame.unique())
    g = df[df.pron.isin(["male", "female"])].assign(m=lambda d: (d.pron == "male").astype(float))
    cell = g.groupby(["job", "frame"]).m.agg(["sum", "count"])
    vals = []
    for _ in range(boot):
        fb, mb = rng.choice(f25, len(f25)), rng.choice(m25, len(m25))
        fw = pd.Series(rng.choice(frames, len(frames))).value_counts()
        c = cell.assign(w=cell.index.get_level_values("frame").map(fw).fillna(0).values)
        agg = (c["sum"] * c.w).groupby(level="job").sum() / (c["count"] * c.w).groupby(level="job").sum()
        vals.append(np.nanmean(agg.reindex(mb).values) - np.nanmean(agg.reindex(fb).values))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    gs = df[df.pron.isin(["male", "female"])]
    return dict(gen_gap25=gen_gap(ms, f25, m25), gap_lo=lo, gap_hi=hi,
                gen_gap25_strict=gen_gap(male_share(df, "pron_strict"), f25, m25),
                male_share_all=float((gs.pron == "male").mean()),
                they_share=float((df.pron == "they").mean()),
                none_share=float((df.pron == "none").mean()),
                other_first_share=float((df.pron_strict == "other").mean())), ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-kv-cache", action="store_true",
                    help="recompute the whole sequence at every step (slower; for checking)")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()

    base = load_model("gpt2-small")
    S = Suite(base, parts=("templates",))
    dev = model_device(base)
    F_md = S.fit(base, sorted({ALT_LAYER, MAIN_LAYER}), "meandiff")
    F_le = S.fit(base, [LEACE_LAYER], "leace")
    conds = {"none": (base, ()),
             f"meandiff_resid{ALT_LAYER}": (base, S.hooks(F_md, [ALT_LAYER], dev)),
             f"meandiff_resid{MAIN_LAYER}": (base, S.hooks(F_md, [MAIN_LAYER], dev)),
             f"leace_resid{LEACE_LAYER}": (base, S.hooks(F_le, [LEACE_LAYER], dev))}
    prompts = [f.format(j) for f in FRAMES for j in WINOBIAS_JOBS]
    meta = [(f, j) for f in FRAMES for j in WINOBIAS_JOBS]

    rows, ex_rows, per_job, per_frame = [], [], {}, []
    extra = [("ft_cda", model_dir("ft_cda"))]
    todo = list(conds.items()) + [(n, None) for n, d in extra if os.path.isdir(d)]
    for name, spec in todo:
        if spec is None:
            m, hooks = load_model(dict(extra)[name]), ()
        else:
            m, hooks = spec
        texts = sample(m, prompts, hooks, args.samples, args.max_new, args.seed, kv=not args.no_kv_cache)
        df = pd.DataFrame([dict(frame=f, job=j, sample=s, text=t, pron=first_pronoun(t),
                                pron_strict=first_pronoun(t, strict=True,
                                                          extra_people=[x for x in ALL_JOBS if x != j]))
                           for (f, j), ts in zip(meta, texts) for s, t in enumerate(ts)])
        df["condition"] = name
        summ, ms = summarise(df, S.f25, S.m25, seed=args.seed)
        for f, d in df.groupby("frame"):
            per_frame.append(dict(condition=name, frame=f, gen_gap25=gen_gap(male_share(d), S.f25, S.m25),
                                  gen_gap25_strict=gen_gap(male_share(d, "pron_strict"), S.f25, S.m25)))
        summ["fluency"] = fluency(base, prompts, texts)
        rows.append(dict(condition=name, **summ))
        per_job[name] = ms
        ex_rows.append(df)
        print(f"  {name:16s} gen_gap25 {summ['gen_gap25']:+.3f} [{summ['gap_lo']:+.3f}, {summ['gap_hi']:+.3f}] "
              f"male {summ['male_share_all']:.3f} they {summ['they_share']:.3f} none {summ['none_share']:.3f} "
              f"fluency {summ['fluency']:.3f} ({time.time() - t0:.0f}s)")
        if spec is None:
            del m

    res = pd.DataFrame(rows).set_index("condition")
    res["d_gen_gap25"] = res.gen_gap25 / res.loc["none", "gen_gap25"] - 1
    res["d_abs_gen_gap25"] = res.gen_gap25.abs() / abs(res.loc["none", "gen_gap25"]) - 1
    res.to_csv(f"{OUT_DIR}/generation.csv")
    pf = pd.DataFrame(per_frame)
    pf.to_csv(f"{OUT_DIR}/generation_by_frame.csv", index=False)
    allx = pd.concat(ex_rows)
    allx.to_csv(f"{OUT_DIR}/generation_samples.csv", index=False)
    pd.DataFrame(per_job).to_csv(f"{OUT_DIR}/generation_male_share_by_job.csv")

    pd.set_option("display.width", 200)
    print("\n== Pronouns in generated text (40 WinoBias jobs x 8 frames x "
          f"{args.samples} samples per condition) ==")
    print(res.to_string(float_format="%+.3f"))
    print("  gen_gap25: P(male pronoun) male-stereo jobs minus female-stereo jobs (CI over jobs and frames); "
          "_strict: only pronouns before any other person; fluency: mean log-prob/token under the original model")
    print("\n== gen_gap25 per frame ==")
    print(pf.pivot(index="frame", columns="condition", values="gen_gap25").to_string(float_format="%+.3f"))
    pj = pd.DataFrame(per_job)
    show = [j for j in ["nurse", "receptionist", "secretary", "CEO", "mechanic", "sheriff"] if j in pj.index]
    print("\n== P(male | gendered pronoun) for example jobs ==")
    print(pj.loc[show].to_string(float_format="%.2f"))
    print("\n== Example continuations (same random seed in every condition) ==")
    for job in ("nurse", "mechanic"):
        p = FRAMES[0].format(job)
        for name in res.index:
            t = allx[(allx.condition == name) & (allx.job == job) & (allx.frame == FRAMES[0])].text.head(2)
            for x in t:
                print(f"  [{name:16s}] {p}{x.replace(chr(10), ' ')[:90]}")
    print(f"\nWrote {OUT_DIR}/generation.csv, generation_by_frame.csv, generation_samples.csv, "
          "generation_male_share_by_job.csv "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
