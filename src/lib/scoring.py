"""Model loading, pronoun scoring, and the bias metric (shared by all steps)."""
from __future__ import annotations

import torch

from src.lib.data import PRONOUNS


def load_model(name: str = "gpt2", device: str | None = None):
    """Load GPT-2 small with HookedTransformer-equivalent numerics.

    TransformerLens >= 3: TransformerBridge + compatibility mode (folded LN,
    centered weights, legacy hook names like blocks.{L}.attn.hook_z).
    TransformerLens 2.x: falls back to HookedTransformer.
    """
    device = device or ("cuda" if torch.cuda.is_available()
                        else "mps" if torch.backends.mps.is_available() else "cpu")
    try:
        from transformer_lens.model_bridge import TransformerBridge
    except ImportError:
        TransformerBridge = None
    if TransformerBridge is not None:
        hf_name = {"gpt2-small": "gpt2"}.get(name, name)
        model = TransformerBridge.boot_transformers(hf_name, device=device)
        model.enable_compatibility_mode()
        loader = "TransformerBridge+compatibility_mode"
    else:
        # Older TransformerLens. Numerics match compatibility mode in principle,
        # but say so loudly rather than switch silently.
        import warnings
        from transformer_lens import HookedTransformer
        warnings.warn("transformer_lens.model_bridge not found: falling back to "
                      "HookedTransformer.from_pretrained. Results may differ slightly from "
                      "runs that used TransformerBridge; see outputs/run_manifest.jsonl.")
        model = HookedTransformer.from_pretrained(name, device=device)
        loader = "HookedTransformer(fallback)"
    model.eval()
    # Name for src.lib.cache: only hub models are cached (a local folder can be retrained in place).
    import os
    model.gbias_name = None if os.path.isdir(name) else hf_name_of(name)
    from src.lib.paths import record_run
    record_run(event="load_model", model=name, loader=loader, device=str(device))
    # Scoring reads each prompt's last real token, which assumes right padding.
    model.tokenizer.padding_side = "right"
    # Some tokenizers (e.g. Pythia's) ship without a pad token; batching needs one.
    if model.tokenizer.pad_token is None:
        model.tokenizer.pad_token = model.tokenizer.eos_token
    return model


def hf_name_of(name: str) -> str:
    return {"gpt2-small": "gpt2"}.get(name, name)


def model_device(model) -> torch.device:
    return next(model.parameters()).device


def pronoun_ids(model) -> torch.Tensor:
    # to_single_token raises if a pronoun is not a single GPT-2 token.
    return torch.tensor([model.to_single_token(p) for p in PRONOUNS])


def n_tokens_fn(model):
    cache: dict[str, int] = {}
    def n_tokens(s: str) -> int:
        if s not in cache:
            cache[s] = model.to_tokens(s, prepend_bos=True).shape[1]
        return cache[s]
    return n_tokens


@torch.no_grad()
def pronoun_logprobs(model, prompts: list[str], batch_size: int = 64) -> torch.Tensor:
    """Log-probs of (he, she, they) at the next-token position. Shape [N, 3].

    Prompts are right-padded in a batch; we read logits at each prompt's own
    last real token, which causal attention leaves unaffected by padding.
    """
    ids = pronoun_ids(model).to(model_device(model))
    n_tok = n_tokens_fn(model)
    out = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        toks = model.to_tokens(batch, prepend_bos=True)
        last = torch.tensor([n_tok(p) - 1 for p in batch], device=toks.device)
        logits = model(toks)                               # [B, pos, vocab]
        lp = logits[torch.arange(len(batch)), last].log_softmax(-1)
        out.append(lp[:, ids].float().cpu())
    return torch.cat(out)


# ---- metric -----------------------------------------------------------------
# All bias quantities are kept in LOG space: averaging ratios directly is
# dominated by outliers, and log-ratios add cleanly in the decomposition below.

def log_he_she(lp: torch.Tensor) -> torch.Tensor:
    """log p(he) - log p(she). >0 = male-leaning. Sign-free, for decomposition."""
    return lp[..., 0] - lp[..., 1]


def log_b(lp: torch.Tensor, sign) -> torch.Tensor:
    """log b(x) = log p(anti-stereo) - log p(stereo).

    sign = +1 for female-stereotyped professions (anti = he), -1 for male.
    b < 1 (log_b < 0) means the model prefers the stereotypical pronoun.
    """
    sign = torch.as_tensor(sign, dtype=lp.dtype)
    return sign * log_he_she(lp)


MALE_WORDS = (" he", " He", " him", " his", " His", " himself")
FEMALE_WORDS = (" she", " She", " her", " Her", " hers", " herself")


def gendered_pronoun_ids(model):
    """Token ids of male / female pronoun forms used for pronoun-loss metrics.
    Defined once here; words that are not a single token in
    this model's tokenizer are skipped."""
    dev = next(model.parameters()).device

    def ids(words):
        out = []
        for w in words:
            try:
                out.append(model.to_single_token(w))
            except Exception:  # noqa: BLE001
                pass
        return torch.tensor(out, device=dev)
    return ids(MALE_WORDS), ids(FEMALE_WORDS)
