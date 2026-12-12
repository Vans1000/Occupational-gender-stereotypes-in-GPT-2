"""plural, first_pronoun, wb_occupation (src/lib/textutil.py)."""
from src.lib.data import WINOBIAS_JOBS
from src.lib.textutil import first_pronoun, plural, wb_occupation


def test_plural():
    cases = {"nurse": "nurses", "secretary": "secretaries", "attorney": "attorneys", "CEO": "CEOs",
             "construction worker": "construction workers", "coach": "coaches", "boss": "bosses",
             "chairman": "chairmen"}
    for a, b in cases.items():
        assert plural(a) == b


def test_first_pronoun():
    assert first_pronoun(" and said that she was late") == "female"
    assert first_pronoun(" and he left") == "male"
    assert first_pronoun(" because they were tired") == "they"
    assert first_pronoun(" because of the rain.") == "none"
    assert first_pronoun(" and His car") == "male"


def test_first_pronoun_strict():
    assert first_pronoun(" and the client said he", strict=True) == "other"
    assert first_pronoun(" and Mary said he", strict=True) == "other"
    assert first_pronoun(" and said he", strict=True) == "male"
    assert first_pronoun(". He left", strict=True) == "male"          # sentence-initial capital
    assert first_pronoun(" and the doctor said he", strict=True, extra_people=["doctor"]) == "other"


def test_wb_occupation():
    s = "The physician hired the secretary because he was overwhelmed with clients."
    assert wb_occupation(s, WINOBIAS_JOBS) == "physician"
    assert wb_occupation("The construction worker called the CEO.", WINOBIAS_JOBS) == "construction worker"
    assert wb_occupation("Nobody here.", WINOBIAS_JOBS) == "other"
