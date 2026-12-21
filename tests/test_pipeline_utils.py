import numpy as np

import src.pipeline_utils as pipeline_utils
from src.match_utils import build_faiss_index
from src.pipeline_utils import find_similar_app_ids, get_matches


BASE_APPS = [100, 200, 300, 400]
BASE_INDICES = [0, 1, 2, 3]
EMBEDDINGS = np.array(
    [
        [1.0, 0.0],
        [0.8, 0.2],
        [0.0, 1.0],
        [-1.0, 0.0],
    ],
    dtype=np.float32,
)


def build_test_index():
    return build_faiss_index(EMBEDDINGS.copy())


def test_find_similar_app_ids_excludes_self_and_returns_requested_count(monkeypatch):
    def fake_get_features(
        app_id,
        preprocess,
        model,
        match_precomputed_pipeline=False,
        device=None,
    ):
        assert app_id == 100
        assert device == "cpu"
        return EMBEDDINGS[[0]]

    monkeypatch.setattr(pipeline_utils, "get_features", fake_get_features)

    matches = find_similar_app_ids(
        100,
        None,
        None,
        build_test_index(),
        BASE_APPS,
        BASE_INDICES,
        num_neighbors=2,
        device="cpu",
    )

    assert matches == [[200, 300]]


def test_find_similar_app_ids_truncates_external_query_results(monkeypatch):
    monkeypatch.setattr(
        pipeline_utils,
        "get_features",
        lambda *args, **kwargs: EMBEDDINGS[[0]],
    )

    matches = find_similar_app_ids(
        999,
        None,
        None,
        build_test_index(),
        BASE_APPS,
        BASE_INDICES,
        num_neighbors=2,
    )

    assert matches == [[100, 200]]


def test_get_matches_honors_num_neighbors_for_precomputed_results():
    precomputed_matches = np.array([[0, 1, 2, 3]])

    matches = get_matches(
        100,
        precomputed_matches,
        BASE_APPS,
        None,
        None,
        build_test_index(),
        BASE_APPS,
        BASE_INDICES,
        num_neighbors=1,
    )

    assert matches == [[200]]


def test_get_matches_tops_up_legacy_precomputed_results_from_index():
    precomputed_matches = np.array([[0, 1]])

    matches = get_matches(
        100,
        precomputed_matches,
        BASE_APPS,
        None,
        None,
        build_test_index(),
        BASE_APPS,
        BASE_INDICES,
        num_neighbors=2,
    )

    assert matches == [[200, 300]]
