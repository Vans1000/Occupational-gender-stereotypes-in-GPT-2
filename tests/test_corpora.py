"""Pure-Python parts of the dataset loaders (src/lib/corpora.py)."""
import re

from src.lib.corpora import CROWS_URL, REVISIONS, STEREOSET_URL, wikitext_articles


def test_articles_keep_sections():
    lines = [" = Valkyria = ", "", " text a ", " = = Gameplay = = ", " more ", " = Tower = ", " b "]
    docs = wikitext_articles(lines)
    assert len(docs) == 2
    assert "Gameplay" in docs[0] and docs[1].startswith(" = Tower = ")


def test_sources_are_pinned():
    sha = re.compile(r"/[0-9a-f]{40}/")
    assert sha.search(CROWS_URL) and sha.search(STEREOSET_URL)
    assert all(re.fullmatch(r"[0-9a-f]{40}", r) for r in REVISIONS.values())
