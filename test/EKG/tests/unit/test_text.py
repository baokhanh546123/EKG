from eskg.utils.text import normalize_key, normalize_surface


def test_normalize_surface_strips_punctuation_and_possessive():
    assert normalize_surface("  Obama's, ") == "Obama"
    assert normalize_surface(None) is None


def test_normalize_key_folds_accents_case_and_article():
    assert normalize_key("The Université de Paris.") == "universite de paris"
    assert normalize_key("St. Louis") == "st louis"
