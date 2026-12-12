"""Gender swap for counterfactual data augmentation (src/lib/cda.py)."""
import pytest

from src.lib.cda import gender_swap, her_table

GRID = [
    # object 'her' before verbs, adverbs and predicative adjectives (the old rule gave 'his')
    ("I saw her yesterday.", "I saw him yesterday."),
    ("Let her go home.", "Let him go home."),
    ("He helped her finish the job.", "She helped him finish the job."),
    ("They made her famous.", "They made him famous."),
    ("She told her quickly.", "He told him quickly."),
    ("They found her dangerous.", "They found him dangerous."),
    # object 'her' before punctuation / function words
    ("I gave it to her.", "I gave it to him."),
    ("He gave her his book; the book is hers, not his.", "She gave him her book; the book is his, not hers."),
    # possessive 'her'
    ("Her mother said she was late.", "His father said he was late."),
    ("with her own hands", "with his own hands"),
    ("her famous painting", "his famous painting"),
    ("her family", "his family"),
    ("I called her parent.", "I called his parent."),
    ("He met her relative.", "She met his relative."),
    ("her careless remark", "his careless remark"),
    # male forms
    ("him and his dog", "her and her dog"),
    ("The book is his.", "The book is hers."),
    ("He hurt himself.", "She hurt herself."),
    # pairs added in this version
    ("Ms. Smith and Mr. Jones", "Mr. Smith and Mrs. Jones"),
    ("The waitress and her nephews", "The waiter and his nieces"),
    ("my uncles and aunts", "my aunts and uncles"),
    ("the nun and the monk", "the monk and the nun"),
    ("The waiters", "The waitresses"),
    # titles before names
    ("Lady Gaga sang.", "Lord Gaga sang."),
    ("Sir Paul arrived.", "Dame Paul arrived."),
    ("The lady sang.", "The gentleman sang."),
    # case
    ("HE SAID", "SHE SAID"),
]


@pytest.mark.parametrize("src,want", GRID)
def test_grid(src, want):
    assert gender_swap(src) == want


def test_table_overrides_rules():
    t = her_table(["he made his debut", "his debut album", "his debut",
                   "let him win", "let him win", "watch him win"])
    assert t["debut"] is False and t["win"] is True
    assert gender_swap("She made her debut in 1990.", t) == "He made his debut in 1990."
    assert gender_swap("Let her win.", t) == "Let him win."


def test_table_needs_evidence():
    assert "rare" not in her_table(["his rare", "him rare"])            # too few, no decision


def test_tagger_offsets_override():
    s = "They saw her dog."
    i = s.index("her")
    assert gender_swap(s) == "They saw his dog."
    assert gender_swap(s, her_tags={i: True}) == "They saw him dog."  # tag says object


def test_object_and_possessive_symmetry():
    """Swapping twice returns the original for unambiguous sentences."""
    for s in ("He gave her the book.", "She thanked him.", "His mother called her."):
        assert gender_swap(gender_swap(s)) == s
