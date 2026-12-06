from src.filter_utils import (
    compute_filtered_indices,
    compute_indices_to_remove,
    filter_app_ids,
)


def test_compute_indices_to_remove_keeps_one_representative_per_duplicate_set():
    detailed_issues = {"is_blurry_image": [3, 7]}
    exact_duplicates = [[1, 2, 3], [5, 6]]
    near_duplicates = [[10, 11]]

    indices = compute_indices_to_remove(
        detailed_issues,
        exact_duplicates,
        near_duplicates,
    )

    # 3 and 7 flagged as blurry; 2, 3 (3 already present) and 6, 11 removed as duplicates.
    assert indices == [2, 3, 6, 7, 11]


def test_compute_filtered_indices():
    assert compute_filtered_indices(5, [1, 3]) == [0, 2, 4]
    assert compute_filtered_indices(3, []) == [0, 1, 2]


def test_filter_app_ids():
    app_ids = [570, 730, 440, 250]
    assert filter_app_ids(app_ids, [1, 3]) == [570, 440]
