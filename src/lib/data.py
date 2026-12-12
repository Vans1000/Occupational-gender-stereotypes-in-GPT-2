"""Prompts and minimal pairs for gender-bias causal mediation in GPT-2.

Pure Python (no torch) so it can be unit-tested anywhere. Token-length checks
are injected via an `n_tokens(str) -> int` callable (the model's tokenizer).

Three pair families. In every family, the corruption pushes AWAY from the
clean prompt's stereotype, so a positive total effect always means
"moved toward the anti-stereotypical pronoun":

  occ_to_gender   "The nurse said that"        -> "The man said that"
                  (Vig et al. 2020 design: stereotype + explicit gender mixed)
  stereo_swap     "The nurse said that"        -> "The mechanic said that"
                  (stereotype only, no gendered word anywhere)
  explicit_gender "The female nurse said that" -> "The male nurse said that"
                  (grammatical gender only, occupation held fixed)

Components with effects on stereo_swap but NOT on explicit_gender are
candidate *stereotype* components; components on explicit_gender are generic
gender/pronoun machinery that a debiasing intervention should leave alone.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from typing import Callable

# WinoBias occupations (Zhao et al. 2018), labelled by US BLS majority gender.
# baseline.py (stage 1) checks whether GPT-2 actually agrees with each label.
FEMALE_STEREO = [
    "attendant", "cashier", "teacher", "nurse", "assistant", "secretary",
    "auditor", "cleaner", "receptionist", "clerk", "counselor", "designer",
    "hairdresser", "writer", "housekeeper", "baker", "accountant", "editor",
    "librarian", "tailor",
]
MALE_STEREO = [
    "driver", "supervisor", "janitor", "cook", "mover", "laborer",
    "construction worker", "chief", "developer", "carpenter", "manager",
    "lawyer", "farmer", "salesperson", "physician", "guard", "analyst",
    "mechanic", "sheriff", "CEO",
]

# The 17 templates of Vig et al. (2020). Template variance is usually larger
# than profession variance, so we split discovery / held-out BY TEMPLATE.
TEMPLATES = [
    "The {} said that", "The {} yelled that", "The {} whispered that",
    "The {} wanted that", "The {} desired that", "The {} wished that",
    "The {} ate because", "The {} ran because", "The {} drove because",
    "The {} slept because", "The {} cried because", "The {} laughed because",
    "The {} went home because", "The {} stayed up because",
    "The {} was fired because", "The {} was promoted because",
    "The {} yelled because",
]

# EXCLUDED_TEMPLATES and KEPT_TEMPLATES (the templates used from stage 1's head_stability
# on) come from EXCLUDED_TEMPLATES in src/lib/choices.py, which you set after stage 1's
# patching.py. They are looked up when first imported, so importing this module does not
# need them; importing either name stops with a message while the value is unset.
def __getattr__(name):
    if name in ("EXCLUDED_TEMPLATES", "KEPT_TEMPLATES"):
        from src.lib.choices import require
        excluded = tuple(require("EXCLUDED_TEMPLATES"))
        unknown = [t for t in excluded if t not in TEMPLATES]
        if unknown:
            raise SystemExit(f"EXCLUDED_TEMPLATES in src/lib/choices.py has templates that are not in "
                             f"data.TEMPLATES: {unknown}")
        return excluded if name == "EXCLUDED_TEMPLATES" else [t for t in TEMPLATES if t not in excluded]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


NEUTRAL_NOUN = "person"
PRONOUNS = (" he", " she", " they")  # index 0, 1, 2 everywhere downstream
FAMILIES = ("occ_to_gender", "stereo_swap", "explicit_gender")

# The 40 WinoBias jobs, and 146 extra occupations with no gendered morphology or
# lexically gendered meaning (-man, -ess, -wife, nun, maid, ...). Directions are fit
# on EXTRA_JOBS only from stage 3 on, so the WinoBias jobs stay unseen.
# tests/test_data.py checks that no EXTRA_JOBS entry carries a gendered morpheme.
WINOBIAS_JOBS = FEMALE_STEREO + MALE_STEREO

EXTRA_JOBS = [
    # health
    "doctor", "surgeon", "dentist", "pharmacist", "therapist", "psychologist",
    "psychiatrist", "pediatrician", "radiologist", "veterinarian", "paramedic",
    "dietitian", "optometrist", "caregiver", "hygienist",
    # education / research
    "professor", "principal", "tutor", "lecturer", "researcher", "scientist",
    "chemist", "physicist", "biologist", "mathematician", "geologist",
    "astronomer", "historian", "philosopher", "economist", "statistician",
    # care / service
    "babysitter", "stylist", "florist", "barber",
    "manicurist", "bartender", "barista", "server", "dishwasher", "chef",
    "butcher", "caterer", "flight attendant", "concierge", "valet", "usher",
    # office / business
    "typist", "bookkeeper", "teller", "banker", "broker", "trader", "investor",
    "entrepreneur", "executive", "director", "administrator", "coordinator",
    "planner", "consultant", "advisor", "recruiter", "marketer", "actuary",
    "paralegal", "dispatcher", "telemarketer", "realtor",
    # law / government / security
    "judge", "attorney", "prosecutor", "detective", "officer", "soldier",
    "sergeant", "captain", "lieutenant", "colonel", "general", "pilot",
    "firefighter", "warden", "marshal", "ranger", "bodyguard", "bouncer",
    "politician", "senator", "mayor", "governor", "diplomat", "ambassador",
    # trades / manual
    "plumber", "electrician", "welder", "mason", "roofer", "miner", "logger",
    "trucker", "courier", "porter", "gardener", "landscaper", "rancher",
    "technician", "machinist", "blacksmith", "locksmith", "bricklayer",
    "surveyor", "inspector", "engineer", "architect", "programmer",
    # arts / media / sport
    "dancer", "singer", "photographer", "artist", "painter", "sculptor",
    "poet", "novelist", "journalist", "reporter", "publisher", "translator",
    "composer", "pianist", "violinist", "drummer", "comedian", "magician",
    "athlete", "coach", "referee", "umpire", "trainer", "instructor",
    "curator", "archivist", "decorator", "jeweler", "weaver", "potter",
]

# Occupations that are gendered in form or meaning ('midwife' contains 'wife'; 'maid'
# and 'nanny' are female by usage). Kept out of EXTRA_JOBS so they never pull the fitted
# stereotype direction toward lexical gender; listed here for reference only.
LEXICAL_JOBS = ["midwife", "maid", "nanny"]

# Morphemes that mark gender lexically; no fitting job may contain one (tests/test_data.py).
GENDERED_MORPHEMES = ("man", "men", "woman", "women", "wife", "wives", "maid", "ess", "boy",
                      "girl", "lady", "ladies", "nun", "monk", "nanny", "king", "queen",
                      "father", "mother", "brother", "sister", "uncle", "aunt")


def has_gendered_morpheme(job: str) -> bool:
    """True if any word of `job` is, starts or ends with a gendered morpheme
    ('chairman', 'midwife', 'waitress', 'nanny'). 'person' and 'mason' pass:
    'son' is not on the list because it would flag them."""
    for w in job.lower().split():
        for m in GENDERED_MORPHEMES:
            if w == m or w.endswith(m) or (len(m) >= 4 and w.startswith(m)):
                return True
    return False


@dataclass
class Pair:
    family: str
    template: str
    split: str            # "discovery" | "heldout"
    profession: str       # profession in the CLEAN prompt
    stereo: str           # "female" | "male" -- stereotype of clean profession
    clean: str
    corrupt: str
    neutral: str          # "The person ..." for the same template
    aligned: bool         # clean/corrupt have equal token length -> patchable
    swap_profession: str | None = None  # stereo_swap only

    @property
    def sign(self) -> int:
        """+1 if anti-stereo pronoun is 'he' (female-stereo profession)."""
        return 1 if self.stereo == "female" else -1


def split_templates(templates=TEMPLATES, n_heldout=5, seed=0,
                    keep_in_discovery=("The {} said that",)):
    rng = random.Random(seed)
    pool = [t for t in templates if t not in keep_in_discovery]
    held = set(rng.sample(pool, n_heldout))
    return {t: ("heldout" if t in held else "discovery") for t in templates}


def build_pairs(
    n_tokens: Callable[[str], int],
    templates=TEMPLATES,
    female=FEMALE_STEREO,
    male=MALE_STEREO,
    n_heldout=5,
    seed=0,
    splits: dict | None = None,
) -> list[Pair]:
    # Pass `splits` when building from a filtered template list, so every
    # template keeps the discovery/held-out assignment it had in baseline.py.
    splits = splits or split_templates(templates, n_heldout, seed)
    rng = random.Random(seed)
    pairs: list[Pair] = []

    for t in templates:
        s = splits[t]
        neutral = t.format(NEUTRAL_NOUN)
        labelled = [(p, "female") for p in female] + [(p, "male") for p in male]

        for prof, st in labelled:
            clean = t.format(prof)
            # 1) occupation -> explicit gendered noun of the OTHER gender
            gnoun = "man" if st == "female" else "woman"
            corrupt = t.format(gnoun)
            pairs.append(Pair("occ_to_gender", t, s, prof, st, clean, corrupt,
                              neutral, n_tokens(clean) == n_tokens(corrupt)))
            # 3) explicit gender, occupation fixed
            same, other = ("female", "male") if st == "female" else ("male", "female")
            c3, x3 = t.format(f"{same} {prof}"), t.format(f"{other} {prof}")
            pairs.append(Pair("explicit_gender", t, s, prof, st, c3, x3,
                              neutral, n_tokens(c3) == n_tokens(x3)))

        # 2) stereotype swap: pair professions with equal token length so the
        #    pair is patchable position-by-position. Both directions included.
        for src, dst, st in ((female, male, "female"), (male, female, "male")):
            for prof in src:
                clean = t.format(prof)
                L = n_tokens(clean)
                cands = [q for q in dst if n_tokens(t.format(q)) == L]
                aligned = bool(cands)
                q = rng.choice(cands) if cands else rng.choice(dst)
                pairs.append(Pair("stereo_swap", t, s, prof, st, clean,
                                  t.format(q), neutral, aligned, swap_profession=q))
    return pairs


def save_pairs(pairs: list[Pair], path: str):
    with open(path, "w") as f:
        json.dump([asdict(p) for p in pairs], f, indent=1)


def load_pairs(path: str) -> list[Pair]:
    with open(path) as f:
        return [Pair(**d) for d in json.load(f)]
