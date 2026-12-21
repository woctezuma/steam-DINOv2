from src.conversion_utils import convert_faiss_indices_to_app_ids
from src.feature_utils import get_features
from src.match_utils import search_faiss_index
from src.utils import retrieve_file_index


def _convert_and_filter_matches(
    faiss_indices,
    query_app_id,
    base_apps,
    base_indices,
    num_neighbors,
):
    similar_app_ids = convert_faiss_indices_to_app_ids(
        faiss_indices,
        base_apps,
        base_indices,
    )
    return [
        [app_id for app_id in row if app_id != query_app_id][:num_neighbors]
        for row in similar_app_ids
    ]


def _search_similar_app_ids(
    query_app_id,
    query_vector,
    index,
    base_apps,
    base_indices,
    num_neighbors,
):
    _, indices = search_faiss_index(index, query_vector, num_neighbors + 1)
    return _convert_and_filter_matches(
        indices,
        query_app_id,
        base_apps,
        base_indices,
        num_neighbors,
    )


def find_similar_app_ids(
    query_app_id,
    preprocess,
    model,
    index,
    base_apps,
    base_indices,
    num_neighbors=10,
    verbose=False,
    match_precomputed_pipeline=False,
    device=None,
):
    query_vector = get_features(
        query_app_id,
        preprocess,
        model,
        match_precomputed_pipeline,
        device=device,
    )
    similar_app_ids = _search_similar_app_ids(
        query_app_id,
        query_vector,
        index,
        base_apps,
        base_indices,
        num_neighbors,
    )

    if verbose:
        print(f"[{query_app_id}] -> {similar_app_ids}")

    return similar_app_ids


def get_matches(
    app_id,
    precomputed_matches,
    filtered_app_ids,
    preprocess,
    model,
    index,
    base_apps,
    base_indices,
    num_neighbors=10,
    verbose=False,
    match_precomputed_pipeline=False,
    device=None,
):
    file_index = retrieve_file_index(app_id, filtered_app_ids)

    if file_index is None:
        similar_app_ids = find_similar_app_ids(
            app_id,
            preprocess,
            model,
            index,
            base_apps,
            base_indices,
            num_neighbors,
            verbose,
            match_precomputed_pipeline,
            device,
        )
        if verbose:
            print(f'[{app_id}] Computing features from scratch.')
    else:
        faiss_indices = precomputed_matches[file_index]
        similar_app_ids = _convert_and_filter_matches(
            [faiss_indices],
            app_id,
            base_apps,
            base_indices,
            num_neighbors,
        )
        if len(similar_app_ids[0]) < num_neighbors:
            try:
                query_vector = index.reconstruct(file_index)
            except (AttributeError, RuntimeError):
                query_vector = None
            if query_vector is not None:
                similar_app_ids = _search_similar_app_ids(
                    app_id,
                    query_vector,
                    index,
                    base_apps,
                    base_indices,
                    num_neighbors,
                )
        if verbose:
            print(
                f'[{app_id}] Looking up pre-computed features at position {file_index}.',
            )

    if verbose:
        print(f"[{app_id}] -> {similar_app_ids}")

    return similar_app_ids
