def compute_indices_to_remove(
    detailed_issues,
    exact_duplicates,
    near_duplicates,
):
    indices_to_remove = set()

    for v in detailed_issues.values():
        # NB: issues with duplicates were not included in `detailed_issues`.
        indices_to_remove.update(v)

    for v in exact_duplicates:
        # Skip the first index, so that a representative is kept for exact duplicates.
        indices_to_remove.update(sorted(v)[1:])

    for v in near_duplicates:
        # Skip the first index, so that a representative is kept for near duplicates.
        indices_to_remove.update(sorted(v)[1:])

    return sorted(indices_to_remove)


def compute_filtered_indices(num_images, indices_to_remove):
    removed = set(indices_to_remove)
    return [i for i in range(num_images) if i not in removed]


def filter_app_ids(app_ids, indices_to_remove):
    removed = set(indices_to_remove)
    return [app_id for i, app_id in enumerate(app_ids) if i not in removed]
