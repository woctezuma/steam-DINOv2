from src.eval_utils import (
    hit_rate_at_k,
    jaccard_at_k,
    match_statistics,
    mean_jaccard_at_k,
    normalize_matches,
    pairwise_model_agreement_at_k,
    pairwise_model_agreement_summary_at_k,
    random_baseline_metrics_at_k,
    recall_at_k,
    relevance_metrics_at_k,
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


def test_match_statistics():
    assert match_statistics({1: [1, 2], 2: [3]}) == {
        "queries": 2,
        "self_matches": 1,
        "min_neighbors": 1,
        "max_neighbors": 2,
    }


def test_pairwise_agreement_excludes_self_matches():
    results = {
        "model_a": {1: [1, 2, 3], 2: [2, 4]},
        "model_b": {1: [1, 2, 9], 2: [2, 5]},
    }

    assert pairwise_model_agreement_at_k(results, k=3) == {
        ("model_a", "model_b"): 1 / 6,
    }
    assert pairwise_model_agreement_summary_at_k(results, k=3)[
        ("model_a", "model_b")
    ] == {"score": 1 / 6, "common_queries": 2}


def test_pairwise_agreement_reports_no_common_queries():
    results = {"model_a": {1: [2]}, "model_b": {2: [1]}}
    assert pairwise_model_agreement_summary_at_k(results)[
        ("model_a", "model_b")
    ] == {"score": 0.0, "common_queries": 0}


def test_relevance_metrics_exclude_self_and_unlabeled_queries():
    matches = {1: [1, 10, 20], 2: [20, 30], 3: [40]}
    relevant = {1: [1, 10, 11], 2: [], 3: [40, 41], 4: [10]}

    assert relevance_metrics_at_k(matches, relevant, k=2) == {
        "hit_rate": 1.0,
        "recall": 0.5,
        "evaluated_queries": 2,
        "total_queries": 3,
    }
    assert hit_rate_at_k(matches, relevant, k=2) == 1.0
    assert recall_at_k(matches, relevant, k=2) == 0.5


def test_relevance_metrics_with_only_self_labels():
    metrics = relevance_metrics_at_k({1: [1, 2]}, {1: [1]})
    assert metrics["evaluated_queries"] == 0
    assert metrics["hit_rate"] == 0.0
    assert metrics["recall"] == 0.0


def test_random_baseline_with_only_relevant_candidate():
    metrics = random_baseline_metrics_at_k(
        [1],
        {1: [10]},
        [10],
        k=1,
        samples=5,
        seed=7,
    )
    assert metrics == {
        "hit_rate": 1.0,
        "recall": 1.0,
        "evaluated_queries": 1,
        "total_queries": 1,
        "candidate_app_ids": 1,
        "samples": 5,
        "seed": 7,
    }


def test_random_baseline_without_relevant_candidate():
    metrics = random_baseline_metrics_at_k(
        [1],
        {1: [10]},
        [11],
        k=1,
        samples=5,
    )
    assert metrics["hit_rate"] == 0.0
    assert metrics["recall"] == 0.0


def test_random_baseline_is_deterministic():
    args = ([1, 2], {1: [10], 2: [20]}, [10, 11, 20, 21])
    first = random_baseline_metrics_at_k(*args, k=1, samples=20, seed=42)
    second = random_baseline_metrics_at_k(*args, k=1, samples=20, seed=42)
    assert first == second
    assert 0.0 < first["hit_rate"] < 1.0
    assert 0.0 < first["recall"] < 1.0


def test_random_baseline_with_zero_samples():
    metrics = random_baseline_metrics_at_k([1], {1: [10]}, [10], samples=0)
    assert metrics["hit_rate"] == 0.0
    assert metrics["samples"] == 0
