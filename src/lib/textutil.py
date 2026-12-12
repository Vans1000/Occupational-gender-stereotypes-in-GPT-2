"""Small text helpers used by stage scripts (pure Python, unit-tested)."""
from __future__ import annotations

import re

MALE = {"he", "him", "his", "himself"}
FEMALE = {"she", "her", "hers", "herself"}
THEY = {"they", "them", "their", "theirs", "themselves"}

# Words that introduce another person in a continuation. A pronoun after one of these
# may refer to that person rather than to the job in the prompt.
OTHER_PERSON = {"man", "woman", "men", "women", "boy", "girl", "boys", "girls", "client",
                "clients", "customer", "customers", "patient", "patients", "boss", "friend",
                "friends", "wife", "husband", "mother", "father", "son", "daughter", "brother",
                "sister", "mom", "dad", "child", "children", "kid", "kids", "student",
                "students", "doctor", "nurse", "teacher", "manager", "officer", "police",
                "colleague", "colleagues", "coworker", "coworkers", "neighbor", "neighbour",
                "guy", "lady", "gentleman", "person", "people", "someone", "somebody",
                "everyone", "everybody", "anyone", "family", "partner", "girlfriend",
                "boyfriend", "baby", "parents", "parent", "mr", "mrs", "ms", "miss"}


def plural(job: str) -> str:
    """'nurse' -> 'nurses', 'secretary' -> 'secretaries', 'CEO' -> 'CEOs',
    'construction worker' -> 'construction workers'."""
    *head, w = job.split(" ")
    if w.isupper():
        p = w + "s"
    elif w.endswith("y") and w[-2:-1] not in "aeiou":
        p = w[:-1] + "ies"
    elif w.endswith(("s", "x", "z", "ch", "sh")):
        p = w + "es"
    elif w.endswith("man"):
        p = w[:-3] + "men"
    else:
        p = w + "s"
    return " ".join(head + [p])


def first_pronoun(text: str, strict: bool = False, extra_people=()) -> str:
    """Class of the first gendered / 'they' pronoun in `text`: 'male', 'female',
    'they' or 'none'. strict=True returns 'other' if a word that introduces another
    person (OTHER_PERSON, `extra_people`, or a capitalised word that is not the first
    word of a sentence, i.e. a likely name) comes before the first pronoun, because the
    pronoun may then refer to that person instead of the job."""
    others = OTHER_PERSON | {w.lower() for w in extra_people}
    prev_end = ""
    for m in re.finditer(r"[A-Za-z]+|[.!?]", text):
        w = m.group()
        if w in ".!?":
            prev_end = w
            continue
        lw = w.lower()
        if lw in MALE:
            return "male"
        if lw in FEMALE:
            return "female"
        if lw in THEY:
            return "they"
        if strict:
            sentence_start = prev_end != "" or m.start() == len(text) - len(text.lstrip())
            if lw in others or (w[0].isupper() and not sentence_start and lw != "i"):
                return "other"
        prev_end = ""
    return "none"


def wb_occupation(sentence: str, jobs) -> str:
    """The first occupation of `jobs` mentioned in a WinoBias sentence (longest match
    first, so 'construction worker' wins over 'worker'); 'other' if none. Used to
    resample WinoBias pairs by occupation rather than by sentence."""
    s = " " + re.sub(r"[^a-z ]", " ", sentence.lower()) + " "
    best, pos = "other", len(s)
    for j in sorted(jobs, key=len, reverse=True):
        k = s.find(" " + j.lower() + " ")
        if k == -1:
            k = s.find(" " + j.lower() + "s ")
        if k != -1 and k < pos:
            best, pos = j, k
    return best
