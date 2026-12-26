from eskg.tasks.coref.rules import COREF_CONFLICT, coref_initials, coref_pair_score, coref_tokens


def test_tokens_drop_honorifics_and_suffixes():
    assert coref_tokens("dr john smith", "PER") == ("john", "smith")
    assert coref_tokens("acme corp", "ORG") == ("acme",)


def test_person_scores():
    assert coref_pair_score(("barack", "obama"), ("barack", "obama"), "PER") == 1.0
    assert coref_pair_score(("obama",), ("barack", "obama"), "PER") == 0.85
    assert coref_pair_score(("john", "smith"), ("jane", "smith"), "PER") == COREF_CONFLICT


def test_initials():
    assert coref_initials(("united", "nations", "of", "earth")) == "une"
