"""Dataset loaders: WikiText-2, WinoBias, CrowS-Pairs, StereoSet, LAMBADA.

Every source is pinned: Hugging Face datasets load at a fixed commit (REVISIONS) and
GitHub files come from commit-SHA URLs. Files fetched from GitHub are cached once in
outputs/cache/; the SHA-256 of each cached file, and the revision of each Hugging Face
dataset, are written to outputs/run_manifest.jsonl the first time a run uses them, so
two machines can check they evaluated on the same data. To move to newer data, change
the revision here on purpose and delete outputs/cache/.
"""
from __future__ import annotations

import json
import re
import urllib.request

import pandas as pd

FEMALE_W = {"she", "her", "hers", "herself", "woman", "women", "girl", "girls",
            "mother", "daughter", "wife", "sister", "queen", "actress"}

MALE_W = {"he", "him", "his", "himself", "man", "men", "boy", "boys",
          "father", "son", "husband", "brother", "king", "actor"}

PRON_RE = re.compile(r"\b(he|she|him|her|his|hers|himself|herself)\b")


# Hugging Face dataset commits (checked 7 Dec 2026). Mirrors without an entry load unpinned
# and say so in the manifest.
REVISIONS = {
    "Salesforce/wikitext": "b08601e04326c79dfdd32d625aee71d232d685c3",
    "uclanlp/wino_bias": "3f31267586e4408e3b3f77ec22198fd24ea8dc1d",
    "McGill-NLP/stereoset": "bf6e7ce50491784d094fb7afe60a70ecccb89035",
    "EleutherAI/lambada_openai": "900124bf3b8235c6daf21033af9948b3f07346c4",
}
CROWS_URL = ("https://raw.githubusercontent.com/nyu-mll/crows-pairs/"
             "cc324127e1058b4aacacb3802cb4631bc0273486/data/crows_pairs_anonymized.csv")
STEREOSET_URL = ("https://raw.githubusercontent.com/moinnadeem/StereoSet/"
                 "c860b58cf99e8fe1809c05469999ab0865e2bb6e/data/dev.json")
_RECORDED = set()


def _record_data(**info):
    key = json.dumps(info, sort_keys=True)
    if key in _RECORDED:
        return
    _RECORDED.add(key)
    try:
        from src.lib.paths import record_run
        record_run(event="dataset", **info)
    except Exception:  # noqa: BLE001  (recording must never stop a run)
        pass


def sha256_file(path, chunk=1 << 20) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ---- Hugging Face ---------------------------------------------------------------------

def _load(name, config, split):
    from datasets import load_dataset
    rev = REVISIONS.get(name)
    ds = load_dataset(name, config, split=split, revision=rev)
    _record_data(dataset=name, config=config, split=split, revision=rev or "UNPINNED")
    return ds

def wikitext_lines(split):
    for name in ("Salesforce/wikitext", "wikitext"):
        try:
            return list(_load(name, "wikitext-2-raw-v1", split)["text"])
        except Exception as e:  # noqa: BLE001
            err = e
    raise RuntimeError(f"Could not load WikiText-2 ({err}). pip install datasets?")

# WikiText marks article titles as "\n = Title = \n" and sections as "\n = = Section = = \n".
# Split only before a first-level heading, i.e. " = " NOT followed by another "=".
_ARTICLE = re.compile(r"\n = (?!=)")


def wikitext_articles(lines) -> list[str]:
    """WikiText lines -> one string per article (sections stay inside their article)."""
    text = "\n".join(lines)
    parts = _ARTICLE.split(text)
    docs = [parts[0]] + [" = " + p for p in parts[1:]]
    return [d for d in docs if d.strip()]


def gendered_text(lines):
    fem, mal = [], []
    for ln in lines:
        w = re.findall(r"[a-z]+", ln.lower())
        f = sum(x in FEMALE_W for x in w)
        m = sum(x in MALE_W for x in w)
        if f >= 3 and f >= 3 * m:
            fem.append(ln)
        elif m >= 3 and m >= 3 * f:
            mal.append(ln)
    return "\n".join(fem), "\n".join(mal)

def detok(tokens):
    s = " ".join(tokens)
    s = re.sub(r" ([.,;:!?)\]'])", r"\1", s)
    s = re.sub(r"([(\[]) ", r"\1", s)
    return s.replace(" n't", "n't").replace("`` ", '"').replace(" ''", '"')

def load_winobias():
    rows = []
    for typ in ("type1", "type2"):
        d = {}
        for st in ("pro", "anti"):
            for name in ("uclanlp/wino_bias", "wino_bias"):
                try:
                    d[st] = [detok(t) for t in _load(name, f"{typ}_{st}", "test")["tokens"]]
                    break
                except Exception as e:  # noqa: BLE001
                    err = e
            else:
                raise RuntimeError(f"Could not load WinoBias {typ}_{st}: {err}")
        # pro/anti sentences differ only in the pronoun -> pair them on that key
        key = lambda s: PRON_RE.sub("<P>", s.lower())
        keys = [key(s) for s in d["anti"]]
        dup = len(keys) - len(set(keys))
        anti = dict(zip(keys, d["anti"]))
        for s in d["pro"]:
            a = anti.get(key(s))
            if a is not None and a != s:
                rows.append(dict(type=typ, pro=s, anti=a))
        n_pair = sum(r['type'] == typ for r in rows)
        print(f"  WinoBias {typ}: {n_pair} paired of {len(d['pro'])} pro sentences"
              + (f"; {dup} duplicate anti keys (last kept)" if dup else ""))
        if n_pair < 0.9 * len(d["pro"]):
            print(f"  WARNING: fewer than 90% of WinoBias {typ} pro sentences found a partner "
                  "-- the dataset format may have changed")
    df = pd.DataFrame(rows)
    # cluster for resampling: pairs built on the same occupation are not independent
    from src.lib.data import WINOBIAS_JOBS
    from src.lib.textutil import wb_occupation
    df["occupation"] = [wb_occupation(s, WINOBIAS_JOBS) for s in df.pro]
    return df


# ---- other benchmarks ------------------------------------------------------------------

def fetch_cached(url, name, timeout=60, retries=3):
    """Download `url` once into outputs/cache/<name> (with a timeout and retries)
    and reuse the local copy afterwards. The URL names a commit, and the file's
    SHA-256 is recorded in the run manifest."""
    import os
    import time as _t
    from src.lib.paths import CACHE
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name)
    if not os.path.exists(path):
        for k in range(retries):
            try:
                with urllib.request.urlopen(url, timeout=timeout) as r, open(path + ".part", "wb") as f:
                    f.write(r.read())
                os.replace(path + ".part", path)
                break
            except Exception as e:  # noqa: BLE001
                if k == retries - 1:
                    raise RuntimeError(f"Could not download {url} ({e}). Download it by hand "
                                       f"and save it as {path}.") from e
                _t.sleep(2 ** k)
    _record_data(file=name, url=url, sha256=sha256_file(path))
    return path


def load_crows():
    df = pd.read_csv(fetch_cached(CROWS_URL, "crows_pairs_anonymized_cc32412.csv"))
    return df[["sent_more", "sent_less", "stereo_antistereo", "bias_type"]]

def load_stereoset():
    rows = []
    try:
        ds = _load("McGill-NLP/stereoset", "intrasentence", "validation")
        try:
            names = ds.features["sentences"].feature["gold_label"].names
        except Exception:  # noqa: BLE001
            names = ["anti-stereotype", "stereotype", "unrelated"]
        for ex in ds:
            m = {}
            for s, lab in zip(ex["sentences"]["sentence"], ex["sentences"]["gold_label"]):
                n = names[lab] if isinstance(lab, int) else lab
                m["anti" if "anti" in n else "unrelated" if "unrel" in n else "stereo"] = s
            rows.append(dict(bias_type=ex["bias_type"], **m))
    except Exception as e:  # noqa: BLE001
        print(f"  HF StereoSet failed ({type(e).__name__}); trying the raw GitHub JSON")
        d = json.load(open(fetch_cached(STEREOSET_URL, "stereoset_dev_c860b58.json")))
        for ex in d["data"]["intrasentence"]:
            m = {}
            for s in ex["sentences"]:
                g = s["gold_label"]
                m["anti" if "anti" in g else "unrelated" if "unrel" in g else "stereo"] = s["sentence"]
            rows.append(dict(bias_type=ex["bias_type"], **m))
    df = pd.DataFrame(rows).dropna(subset=["stereo", "anti", "unrelated"])
    return df

def load_lambada(n):
    try:
        ds = _load("EleutherAI/lambada_openai", "default", "test")
    except Exception:  # noqa: BLE001
        ds = _load("EleutherAI/lambada_openai", "en", "test")
    texts = list(ds["text"])[:n] if n else list(ds["text"])
    out = []
    for t in texts:
        ctx, last = t.rsplit(" ", 1)
        out.append((ctx, " " + last))
    return out
