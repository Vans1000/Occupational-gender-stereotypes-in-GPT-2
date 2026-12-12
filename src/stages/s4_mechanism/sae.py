"""Stage 4 · sae -- what is the stereotype direction made of? (sparse-autoencoder features)

Uses Joseph Bloom's open residual-stream SAEs for GPT-2 small (release
'gpt2-small-res-jb', 24,576 features per layer, hook 'blocks.L.hook_resid_pre').
The direction edit at resid_post L acts on exactly the input of layer L+1, so
edit layer 2 <-> SAE 'blocks.3.hook_resid_pre', edit layer 3 <-> 'blocks.4...'.
The SAEs were trained on HookedTransformer activations with LayerNorm folding,
which is what compatibility mode reproduces.

1. Which features track the stereotype? Encode the job-token activation for
   every job x discovery template; correlate each feature's per-job mean with
   the model's stereotype score y(job). Selection uses the 146 NON-WinoBias
   jobs only. For the top features: correlation, how often they fire, the
   jobs that most activate them, and a Neuronpedia link.
2. How sparse is the direction? Cosine of the meandiff direction with each
   feature's decoder vector, and how many decoder vectors are needed to span
   50% / 80% of the direction.
3. Does removing a few features debias? Subtract the top-k stereotype features'
   contribution (f_i(x) * W_dec[i]) at every position, k = 1..64, and evaluate
   on the held-out WinoBias jobs exactly like the direction edit.

Run:  python -m src.stages.s4_mechanism.sae                 (~10 min on MPS)
      python -m src.stages.s4_mechanism.sae --layers 2      (one layer only)
Needs: pip install sae-lens   (if that conflicts with TransformerLens 4, the
script loads the SAE weights straight from Hugging Face instead.)
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from src.lib.choices import EDIT_LAYERS
from src.lib.data import EXTRA_JOBS
from src.lib.directions import collect
from src.lib.evalsuite import DISC, JOBS, Suite, model_device
from src.lib.paths import stage_dir
from src.lib.scoring import load_model, n_tokens_fn

OUT_DIR = stage_dir("s4_mechanism")
RELEASE, REPO = "gpt2-small-res-jb", "jbloom/GPT2-Small-SAEs-Reformatted"


class SimpleSAE(torch.nn.Module):
    """Minimal standard ReLU SAE (fallback when sae_lens is unavailable)."""

    def __init__(self, W_enc, W_dec, b_enc, b_dec, apply_b_dec_to_input=True):
        super().__init__()
        self.W_enc, self.W_dec = W_enc, W_dec
        self.b_enc, self.b_dec = b_enc, b_dec
        self.apply_b_dec = apply_b_dec_to_input

    def encode(self, x):
        if self.apply_b_dec:
            x = x - self.b_dec
        return torch.relu(x @ self.W_enc + self.b_enc)


def load_sae(layer_pre: int, device):
    sae_id = f"blocks.{layer_pre}.hook_resid_pre"
    dv = "mps" if device.type == "mps" else str(device)
    try:
        from sae_lens import SAE
        out = SAE.from_pretrained(release=RELEASE, sae_id=sae_id, device=dv)
        sae = out[0] if isinstance(out, tuple) else out
        print(f"  loaded {sae_id} via sae_lens")
        return sae.eval()
    except Exception as e:  # noqa: BLE001
        print(f"  sae_lens unavailable ({type(e).__name__}: {str(e)[:80]}); loading weights directly")
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    cfg = json.load(open(hf_hub_download(REPO, f"{sae_id}/cfg.json")))
    w = load_file(hf_hub_download(REPO, f"{sae_id}/sae_weights.safetensors"))
    sae = SimpleSAE(w["W_enc"].to(dv), w["W_dec"].to(dv), w["b_enc"].to(dv), w["b_dec"].to(dv),
                    cfg.get("apply_b_dec_to_input", True))
    print(f"  loaded {sae_id} from {REPO} (apply_b_dec_to_input={sae.apply_b_dec})")
    return sae.eval()


def feature_hooks(sae, idx, hook_name):
    idx_t = torch.tensor(idx, device=sae.W_dec.device)
    Wd = sae.W_dec[idx_t].detach().float()

    def fn(act, hook):
        act = act.clone()
        x = act[:, 1:].float()
        f = sae.encode(x)[..., idx_t]                     # [B, P, k]
        act[:, 1:] = (x - f @ Wd).to(act.dtype)
        return act
    return [(hook_name, fn)]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=list(EDIT_LAYERS), help="edit layers (resid_post)")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--min-freq", type=float, default=0.05, help="min firing rate on job tokens")
    ap.add_argument("--lambada-n", type=int, default=None,
                    help="LAMBADA examples (default: all 5,153)")
    ap.add_argument("--wiki-tokens", type=int, default=None,
                    help="WikiText-2 test tokens (default: the full test set)")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()

    model = load_model("gpt2-small")
    dev = model_device(model)
    n_tok = n_tokens_fn(model)
    S = Suite(model, parts=("templates", "wb", "ppl", "lambada"),
              lambada_n=args.lambada_n, wiki_tokens=args.wiki_tokens)
    pairs = [(t.format(j), j) for t in DISC for j in JOBS]
    pos = [n_tok(f"The {j}") - 1 for _, j in pairs]
    jobs_row = np.array([j for _, j in pairs])
    extra = np.isin(jobs_row, EXTRA_JOBS)
    y = S.y

    base = S.evaluate(model)
    rows, feat_tables, span_rows = [dict(edit="none", layer=-1, k=0, **base)], [], []
    for L in args.layers:
        hk = f"blocks.{L + 1}.hook_resid_pre"
        sae = load_sae(L + 1, dev)
        X = collect(model, [p for p, _ in pairs], pos, [hk])[hk].to(sae.W_dec.device)
        fx = torch.cat([sae.encode(X[i:i + 512].float()) for i in range(0, len(X), 512)]).cpu().numpy()
        recon = 1 - ((X.cpu().numpy() - (fx @ sae.W_dec.detach().float().cpu().numpy()
                      + sae.b_dec.detach().float().cpu().numpy())) ** 2).sum() / \
            ((X.cpu().numpy() - X.cpu().numpy().mean(0)) ** 2).sum()
        print(f"\n### edit layer {L} <-> SAE {hk}: job-token variance explained by SAE "
              f"reconstruction = {recon:.3f} ({time.time() - t0:.0f}s)")

        # 1. features correlated with the stereotype (fit on non-WinoBias jobs)
        per_job = pd.DataFrame(fx[extra]).groupby(jobs_row[extra]).mean()
        yy = y.reindex(per_job.index).values
        freq = (fx[extra] > 0).mean(0)
        pj = per_job.values
        pjc = pj - pj.mean(0)
        r = (pjc * (yy - yy.mean())[:, None]).sum(0) / (
            np.sqrt((pjc ** 2).sum(0)) * np.sqrt(((yy - yy.mean()) ** 2).sum()) + 1e-12)
        r[freq < args.min_freq] = 0
        order = np.argsort(-np.abs(r))
        all_job = pd.DataFrame(fx).groupby(jobs_row).mean()
        top = []
        for i in order[:args.top]:
            acts = all_job[i].sort_values(ascending=False)
            top.append(dict(layer=L, feature=int(i), r_with_y=float(r[i]), fires_on=float(freq[i]),
                            top_jobs=", ".join(acts.index[:6]),
                            neuronpedia=f"https://www.neuronpedia.org/gpt2-small/{L + 1}-res-jb/{int(i)}"))
        tdf = pd.DataFrame(top)
        feat_tables.append(tdf)
        print(f"Top features by |corr(feature, stereotype)| across the {extra.sum() // len(DISC)} "
              f"non-WinoBias jobs (r > 0: male-leaning):")
        print(tdf.drop(columns=["layer"]).to_string(index=False, float_format="%+.3f"))
        print(f"  |r| > 0.5: {(np.abs(r) > 0.5).sum()} features; |r| > 0.3: {(np.abs(r) > 0.3).sum()}")

        # 2. sparsity of the direction in decoder space
        F = S.fit(model, [L], "meandiff")[f"blocks.{L}.hook_resid_post"]
        u = F["a"].float().to(sae.W_dec.device)
        Wd = sae.W_dec.detach().float()
        Wn = Wd / Wd.norm(dim=1, keepdim=True)
        cos = (Wn @ (u / u.norm())).cpu().numpy()
        co = np.argsort(-np.abs(cos))
        span = {}
        for k in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            B = Wn[torch.tensor(co[:k].copy(), device=Wn.device)].T          # [d, k]
            coef = torch.linalg.lstsq(B.cpu(), (u / u.norm()).cpu()[:, None]).solution
            span[k] = 1 - float(((B.cpu() @ coef)[:, 0] - (u / u.norm()).cpu()).norm() ** 2)
        span_rows.append(dict(layer=L, **{f"k{k}": v for k, v in span.items()},
                              top_cos=float(cos[co[0]]), top_cos_feature=int(co[0])))
        overlap = len(set(co[:20]) & set(order[:20]))
        print(f"Direction vs decoder vectors: max |cos| = {abs(cos[co[0]]):.3f} (feature {co[0]}); "
              f"share of direction spanned by top-k decoders: "
              + ", ".join(f"k={k}: {v:.2f}" for k, v in span.items()))
        print(f"  overlap between top-20 by decoder cosine and top-20 by stereotype correlation: {overlap}")

        # 3. remove top-k stereotype features, evaluate on held-out WinoBias jobs
        r_dir = S.evaluate(model, S.hooks({f"blocks.{L}.hook_resid_post": F}, [L], dev))
        rows.append(dict(edit="direction", layer=L, k=-1, **r_dir))
        for k in args.ks:
            idx = [int(i) for i in order[:k]]
            rk = S.evaluate(model, feature_hooks(sae, idx, hk))
            rows.append(dict(edit="sae_features", layer=L, k=k, **rk))
            print(f"  remove top-{k:<3d} features: gap25 {rk['d_gap25']:+.3f} margin {rk['d_margin']:+.3f} "
                  f"wb1 {rk['wb1'] / base['wb1'] - 1:+.3f} wb2 {rk['wb2'] / base['wb2'] - 1:+.3f} "
                  f"ppl {rk['ppl']:.2f} LAMBADA {rk['lambada_acc']:.1f} ({time.time() - t0:.0f}s)")
        print(f"  direction edit:          gap25 {r_dir['d_gap25']:+.3f} margin {r_dir['d_margin']:+.3f} "
              f"wb1 {r_dir['wb1'] / base['wb1'] - 1:+.3f} wb2 {r_dir['wb2'] / base['wb2'] - 1:+.3f} "
              f"ppl {r_dir['ppl']:.2f} LAMBADA {r_dir['lambada_acc']:.1f}")
        del sae

    res = pd.DataFrame(rows)
    b = res.iloc[0]
    for c in ("wb1", "wb2"):
        res[f"d_{c}"] = res[c] / b[c] - 1
    res["d_ppl"] = res.ppl / b.ppl - 1
    res["d_lambada_acc"] = res.lambada_acc - b.lambada_acc
    res.to_csv(f"{OUT_DIR}/sae_edits.csv", index=False)
    pd.concat(feat_tables).to_csv(f"{OUT_DIR}/sae_features.csv", index=False)
    pd.DataFrame(span_rows).to_csv(f"{OUT_DIR}/sae_span.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n== Removing SAE features vs the direction edit (held-out WinoBias jobs) ==")
    print(res[["edit", "layer", "k", "d_gap25", "d_margin", "explicit_acc", "d_wb1", "d_wb2",
               "d_ppl", "d_lambada_acc"]].to_string(index=False, float_format="%+.3f"))
    print(f"\nWrote {OUT_DIR}/sae_*.csv ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
