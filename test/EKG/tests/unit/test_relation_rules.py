from eskg.tasks.relation.dependency import extract_dependency_triples
from eskg.tasks.relation.patterns import extract_pattern_triples
from eskg.tasks.relation.rebel import parse_rebel_tokens, plan_token_batches


def _tokens():
    rows = [
        (1, "Obama", "NNP", 3),
        (2, "was", "VBD", 3),
        (3, "born", "VBN", 0),
        (4, "in", "IN", 3),
        (5, "Hawaii", "NNP", 4),
    ]
    return [{"token_idx": i, "text": t, "pos": p, "head": h} for i, t, p, h in rows]


def test_dependency_path_maps_to_place_of_birth():
    mentions = [
        {"text": "Obama", "coarse_type": "PER", "confidence": 0.9, "token_indices": [1]},
        {"text": "Hawaii", "coarse_type": "LOC", "confidence": 0.9, "token_indices": [5]},
    ]
    triples = extract_dependency_triples(_tokens(), mentions)
    assert [(h, r, t) for h, r, t, _ in triples] == [("Obama", "place of birth", "Hawaii")]
    assert 0 < triples[0][3] <= 1


def test_dependency_direction_does_not_depend_on_mention_order():
    mentions = [
        {"text": "Hawaii", "coarse_type": "LOC", "confidence": 0.9, "token_indices": [5]},
        {"text": "Obama", "coarse_type": "PER", "confidence": 0.9, "token_indices": [1]},
    ]
    triples = extract_dependency_triples(_tokens(), mentions)
    assert [(h, r, t) for h, r, t, _ in triples] == [("Obama", "place of birth", "Hawaii")]


def test_pattern_extractor_maps_to_place_of_birth():
    mentions = [
        {"text": "Obama", "coarse_type": "PER", "confidence": 0.9},
        {"text": "Hawaii", "coarse_type": "LOC", "confidence": 0.9},
    ]
    triples = extract_pattern_triples("Obama was born in Hawaii", mentions)
    assert [(h, r, t) for h, r, t, _ in triples] == [("Obama", "place of birth", "Hawaii")]


def test_plan_token_batches_respects_budget_and_max_batch():
    assert plan_token_batches([10, 10, 10, 100], token_budget=40, max_batch=8) == [(0, 3), (3, 4)]
    assert plan_token_batches([1, 1, 1, 1], token_budget=1000, max_batch=2) == [(0, 2), (2, 4)]


def test_parse_rebel_tokens_returns_triple_with_probability():
    tokens = ["<triplet>", "Obama", "<subj>", "Hawaii", "<obj>", "place", "of", "birth", "</s>"]
    triples = parse_rebel_tokens(tokens, [-0.1] * len(tokens), lambda parts: " ".join(parts))
    assert triples[0]["head"] == "Obama" and triples[0]["tail"] == "Hawaii"
    assert triples[0]["type"] == "place of birth"
    assert 0 < triples[0]["probability"] <= 1
