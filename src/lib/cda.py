"""Two-sided gender swap for counterfactual data augmentation. Pure Python.

The hard case is 'her', which is either a possessive determiner ('her book' -> 'his
book') or an object pronoun ('saw her yesterday' -> 'saw him yesterday'). Three ways
to decide, best first:

  1. A part-of-speech tagger, if spaCy and its small English model are installed
     (PRP$ -> his, PRP -> him). `gender_swap_corpus` uses it automatically.
  2. A table learned from the corpus itself: for each following word w, how often the
     corpus has 'his w' versus 'him w'. The male forms are unambiguous, so they label
     the context for free ('her debut' -> his, 'her go' -> him). Build it once with
     `her_table(texts)` and pass it to `gender_swap`.
  3. Rules, used when neither is available or the next word is unseen: punctuation or
     a function word follows -> object; an adverb, a verb that rarely is a noun, or a
     predicative adjective ('made her famous.') follows -> object; otherwise
     possessive.

tests/test_cda.py holds a sentence grid for all three paths' shared rules.
"""
from __future__ import annotations

import re
from collections import Counter

PAIRS = [("he", "she"), ("him", "her"), ("his", "her"), ("himself", "herself"),
         ("man", "woman"), ("men", "women"), ("boy", "girl"), ("boys", "girls"),
         ("father", "mother"), ("fathers", "mothers"), ("son", "daughter"),
         ("sons", "daughters"), ("brother", "sister"), ("brothers", "sisters"),
         ("husband", "wife"), ("husbands", "wives"), ("king", "queen"), ("kings", "queens"),
         ("prince", "princess"), ("princes", "princesses"), ("uncle", "aunt"),
         ("uncles", "aunts"), ("nephew", "niece"), ("nephews", "nieces"),
         ("grandfather", "grandmother"), ("grandfathers", "grandmothers"),
         ("grandson", "granddaughter"), ("grandsons", "granddaughters"),
         ("stepfather", "stepmother"), ("stepson", "stepdaughter"),
         ("boyfriend", "girlfriend"), ("boyfriends", "girlfriends"),
         ("male", "female"), ("males", "females"),
         ("mr", "mrs"), ("actor", "actress"), ("actors", "actresses"),
         ("waiter", "waitress"), ("waiters", "waitresses"),
         ("steward", "stewardess"), ("stewards", "stewardesses"),
         ("monk", "nun"), ("monks", "nuns"), ("widower", "widow"), ("widowers", "widows"),
         ("hero", "heroine"), ("heroes", "heroines"), ("fiance", "fiancee"),
         ("gentleman", "lady"), ("gentlemen", "ladies"), ("dad", "mom"), ("dads", "moms"),
         ("sir", "madam"), ("duke", "duchess"), ("dukes", "duchesses"),
         ("emperor", "empress"), ("lord", "lady"), ("lords", "ladies"),
         # one-way: these have no unambiguous partner, so they map to the common form
         ("ms", "mr"), ("dame", "sir")]
SWAP = {}
for a, b in PAIRS:
    SWAP.setdefault(a, b)
    SWAP.setdefault(b, a)
# Titles before a capitalised name: 'Lady Gaga' -> 'Lord Gaga', 'Sir Paul' -> 'Dame Paul'.
TITLES = {"lady": "lord", "lord": "lady", "sir": "dame", "dame": "sir"}
# Ambiguous forms are resolved from context (see the module docstring):
#   her  -> his (possessive) | him  (object)
#   his  -> her (determiner) | hers (pronoun: 'the book is his .')
#   hers -> his (always a pronoun)
SWAP["her"] = None
SWAP["his"] = None
SWAP["hers"] = "his"

FUNCTION_NEXT = {"to", "and", "the", "a", "an", "in", "that", "as", "for", "with", "from",
                 "at", "by", "on", "of", "or", "but", "when", "after", "before", "out",
                 "up", "back", "again", "into", "about", "over", "down", "off", "away",
                 "is", "was", "are", "were", "too", "now", "then", "not", "if", "because",
                 "while", "until", "since", "so", "than", "through", "around", "behind",
                 "during", "without", "who", "which", "whom", "where", "how", "what", "why",
                 "will", "would", "can", "could", "should", "might", "must", "shall", "may",
                 "has", "had", "have", "did", "does", "do", "be", "been",
                 # a following determiner means 'her'/'his' was not one itself
                 "his", "her", "my", "your", "their", "its", "our", "this", "these", "those",
                 "some", "any", "all", "every", "each", "no", "one", "two", "three"}
# Adverbs and adverbial nouns that follow an object pronoun ('saw her yesterday').
ADVERBS = {"yesterday", "today", "tonight", "tomorrow", "home", "here", "there", "again",
           "once", "twice", "alone", "anyway", "instead", "already", "still", "also",
           "always", "never", "often", "sometimes", "soon", "later", "earlier", "first",
           "last", "well", "very", "much", "more", "less", "most", "least", "everywhere",
           "anywhere", "somewhere", "abroad", "inside", "outside", "upstairs", "downstairs",
           "forward", "aside", "together", "apart", "either", "neither", "both", "even",
           "just", "only", "almost", "quite", "rather", "really", "nearly", "ever"}
# -ly words that are nouns or adjectives, not adverbs ('her family', 'her early work').
LY_NOT_ADVERB = {"family", "early", "only", "daily", "weekly", "monthly", "yearly", "lovely",
                 "friendly", "lonely", "elderly", "ugly", "curly", "holy", "belly", "ally",
                 "rally", "jelly", "lily", "bully", "folly", "holly", "italy", "sally",
                 "molly", "kelly", "emily", "assembly", "supply", "reply", "fly", "july",
                 "anomaly", "melancholy", "homily", "monopoly", "lily", "silly", "jolly",
                 "deadly", "costly", "likely", "unlikely", "orderly", "beastly", "comely",
                 "manly", "womanly", "worldly", "scholarly", "kindly", "only", "timely"}
# Base-form and past verbs that are rarely nouns: 'let her go', 'helped her finish'.
VERBS = {"go", "goes", "come", "finish", "leave", "become", "die", "marry", "sing", "dance",
         "eat", "sleep", "think", "feel", "seem", "know", "say", "tell", "ask", "give", "bring",
         "take", "make", "get", "keep", "find", "see", "hear", "speak", "talk", "stay",
         "wait", "walk", "run", "cry", "laugh", "smile", "leave", "enter", "escape", "decide",
         "realize", "understand", "believe", "remember", "forget", "agree", "refuse",
         "continue", "begin", "start", "stop", "try", "win", "lose", "pass", "move", "live",
         "sit", "stand", "fall", "rise", "grow", "learn", "teach", "write", "read", "pay",
         "buy", "sell", "send", "meet", "join", "follow", "lead", "kill", "save", "hit",
         "went", "came", "finished", "left", "became", "died", "married", "sang", "danced",
         "ate", "slept", "thought", "felt", "seemed", "knew", "said", "told", "asked", "gave",
         "brought", "took", "made", "got", "kept", "found", "saw", "heard", "spoke",
         "talked", "stayed", "waited", "walked", "ran", "cried", "laughed", "smiled",
         "entered", "escaped", "decided", "realized", "understood", "believed",
         "remembered", "forgot", "agreed", "refused", "continued", "began", "started",
         "stopped", "tried", "won", "lost", "passed", "moved", "lived", "sat", "stood",
         "fell", "rose", "grew", "learned", "taught", "wrote", "paid", "bought", "sold",
         "sent", "met", "joined", "followed", "led", "killed", "saved",
         "feels", "seems", "knows", "says", "tells", "makes", "gets", "takes", "gives"}
# Adjectives that, with nothing after them, describe the object: 'made her famous.'
ADJECTIVES = {"famous", "happy", "sad", "angry", "rich", "poor", "free", "safe", "sick", "ill",
              "alive", "dead", "busy", "late", "ready", "sure", "proud", "afraid", "aware",
              "nervous", "uncomfortable", "comfortable", "beautiful", "pretty", "strong",
              "weak", "tired", "upset", "crazy", "mad", "jealous", "guilty", "innocent",
              "responsible", "welcome", "unhappy", "popular", "successful", "smart",
              "clever", "wrong", "right", "awake", "asleep", "alone", "available", "furious",
              "anxious", "excited", "worried", "confused", "calm", "quiet", "silent",
              "sorry", "nice", "kind", "cruel", "honest", "stupid", "special", "important"}
# Only suffixes that almost never end a noun ("-ent", "-ive", "-able" do: parent, relative,
# vegetable), so "called her parent." stays possessive.
ADJ_SUFFIX = ("ous", "ful", "less", "ible")


def _case(src, w):
    if src.isupper() and len(src) > 1:
        return w.upper()
    return w.capitalize() if src[0].isupper() else w


def _next(text, toks, i, m):
    """(next word lowercased or None, punctuation between this word and the next?)."""
    if i + 1 >= len(toks):
        return None, True
    between = text[m.end():toks[i + 1].start()]
    return toks[i + 1].group().lower(), bool(re.search(r"[.,;:!?)\"]", between))


def _stands_alone(text, toks, i, m):
    """True if the word at toks[i] is not followed by a noun phrase: the next word is
    a function word, or punctuation / end of text comes first."""
    nxt, punct = _next(text, toks, i, m)
    return punct or nxt is None or nxt in FUNCTION_NEXT


def _is_adverb(w):
    return w in ADVERBS or (w.endswith("ly") and len(w) > 4 and w not in LY_NOT_ADVERB)


def _is_adjective(w):
    return w in ADJECTIVES or (len(w) > 5 and w.endswith(ADJ_SUFFIX))


def her_is_object(text, toks, i, m, table=None) -> bool:
    """Is 'her' at toks[i] an object pronoun (-> him) rather than a possessive (-> his)?"""
    nxt, punct = _next(text, toks, i, m)
    if punct or nxt is None or nxt in FUNCTION_NEXT:
        return True
    if table is not None and nxt in table:
        return table[nxt]
    if _is_adverb(nxt) or nxt in VERBS:
        return True
    if _is_adjective(nxt):
        # 'made her famous.' (object) vs 'her famous painting' (possessive)
        after, punct2 = _next(text, toks, i + 1, toks[i + 1])
        return punct2 or after is None or after in FUNCTION_NEXT
    return False


def her_table(texts, min_count=3, ratio=2.0) -> dict:
    """{word: True if 'her word' is an object pronoun} from 'his word' / 'him word'
    counts in `texts` (case-insensitive). A word gets a decision only when it was seen
    at least `min_count` times after his/him and one form is `ratio` times the other."""
    his, him = Counter(), Counter()
    pat = re.compile(r"\b(his|him)\s+([A-Za-z]+)")
    for t in texts:
        for a, w in pat.findall(t):
            (his if a.lower() == "his" else him)[w.lower()] += 1
    out = {}
    for w in set(his) | set(him):
        a, b = his[w], him[w]
        if a + b < min_count or w in FUNCTION_NEXT:
            continue
        if b >= ratio * max(a, 1):
            out[w] = True
        elif a >= ratio * max(b, 1):
            out[w] = False
    return out


def gender_swap(text: str, table: dict | None = None, her_tags: dict | None = None) -> str:
    """Swap gendered words in `text`. `table` is her_table()'s output; `her_tags` maps the
    character offset of a 'her' to True (object) / False (possessive), e.g. from a tagger."""
    toks = list(re.finditer(r"[A-Za-z]+", text))
    out, last = [], 0
    for i, m in enumerate(toks):
        w = m.group()
        lw = w.lower()
        if lw not in SWAP:
            continue
        nxt_tok = toks[i + 1] if i + 1 < len(toks) else None
        is_title = (lw in TITLES and w[0].isupper() and nxt_tok is not None
                    and nxt_tok.group()[0].isupper() and text[m.end():nxt_tok.start()] == " ")
        if is_title:
            rep = TITLES[lw]
        elif lw == "her":
            obj = her_tags.get(m.start()) if her_tags else None
            if obj is None:
                obj = her_is_object(text, toks, i, m, table)
            rep = "him" if obj else "his"
        elif lw == "his":
            rep = "hers" if _stands_alone(text, toks, i, m) else "her"
        else:
            rep = SWAP[lw]
        out.append(text[last:m.start()])
        out.append(_case(w, rep))
        last = m.end()
    out.append(text[last:])
    return "".join(out)


def _spacy_tagger():
    """spaCy's small English pipeline if installed, else None."""
    try:
        import spacy
        return spacy.load("en_core_web_sm", disable=["ner", "lemmatizer", "parser"])
    except Exception:  # noqa: BLE001
        return None


def gender_swap_corpus(docs, use_tagger=True, verbose=True) -> tuple[list[str], str]:
    """Swap every document. Uses spaCy's POS tags for 'her' when available (PRP$ ->
    his, PRP -> him); otherwise a his/him table learned from `docs`, then the rules.
    Returns (swapped docs, a short description of the method used)."""
    nlp = _spacy_tagger() if use_tagger else None
    table = her_table(docs)
    if nlp is None:
        method = f"his/him table from the corpus ({len(table)} words) + rules"
        if verbose:
            print(f"  gender swap: spaCy not available; using {method}")
        return [gender_swap(d, table) for d in docs], method
    method = "spaCy en_core_web_sm POS tags for 'her' (+ table and rules for the rest)"
    if verbose:
        print(f"  gender swap: {method}")
    out = []
    for d, doc in zip(docs, nlp.pipe(docs, batch_size=64)):
        tags = {t.idx: (t.tag_ == "PRP") for t in doc if t.lower_ == "her" and t.tag_ in ("PRP", "PRP$")}
        out.append(gender_swap(d, table, tags))
    return out, method
