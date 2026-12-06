from src.eval_utils import (
    hit_rate_at_k,
    jaccard_at_k,
    mean_jaccard_at_k,
    normalize_matches,
    pairwise_model_agreement_at_k,
)


def test_normalize_matches_converts_str_keys_and_values():
    matches = {"570": ["570", 1948290], "1063730": [1063730]}
    normalized = normalize_matches(matches)

    assert normalized == {570: [570, 1948290], 1063730: [1063730]}


def test_jaccard_at_k_perfect_overlap():
    assert jaccard_at_k([1, 2, 3], [3, 2, 1], k=3) == 1.0


def test_jaccard_at_k_partial_overlap():
    assert jaccard_at_k([1, 2, 3, 4], [1, 2, 5, 6], k=4) == 1 / 3


def test_jaccard_at_k_respects_k():
    assert jaccard_at_k([1, 2, 3, 4], [1, 2, 9, 9], k=2) == 1.0
    assert jaccard_at_k([1, 2, 3, 4], [3, 4, 9, 9], k=2) == 0.0


def test_jaccard_at_k_empty():
    assert jaccard_at_k([], [], k=10) == 0.0


def test_mean_jaccard_at_k():
    retrieved = [[1, 2, 3], [4, 5, 6]]
    reference = [1, 2, 3]

    assert mean_jaccard_at_k(retrieved, reference, k=3) == 0.5


def test_pairwise_model_agreement_at_k():
    results = {
        "model_a": {1: [1, 2, 3], 2: [4, 5, 6]},
        "model_b": {1: [1, 2, 3], 2: [4, 5, 7]},
        "model_c": {1: [9, 9, 9], 2: [4, 5, 6]},
    }
    agreement = pairwise_model_agreement_at_k(results, k=3)

    assert agreement[("model_a", "model_b")] == 0.75
    assert agreement[("model_a", "model_c")] == 0.5
    assert agreement[("model_b", "model_c")] == 0.25


def test_hit_rate_at_k():
    matches = {1: [10, 20, 30], 2: [40, 50, 60], 3: [70, 80, 90]}
    relevant = {1: {20}, 2: {99}, 3: {70}}

    assert hit_rate_at_k(matches, relevant, k=3) == 2 / 3


def test_hit_rate_at_k_respects_k():
    matches = {1: [10, 20, 30]}
    relevant = {1: {30}}

    assert hit_rate_at_k(matches, relevant, k=2) == 0.0
    assert hit_rate_at_k(matches, relevant, k=3) == 1.0


def test_hit_rate_at_k_no_queries():
    assert hit_rate_at_k({}, {1: {2}}, k=10) == 0.0
