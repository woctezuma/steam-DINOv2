def normalize_matches(matches):
    return {
        int(query): [int(app_id) for app_id in similar]
        for query, similar in matches.items()
    }


def jaccard_at_k(list_a, list_b, k=10):
    set_a = set(list_a[:k])
    set_b = set(list_b[:k])

    intersection = set_a & set_b
    union = set_a | set_b

    if not union:
        return 0.0

    return len(intersection) / len(union)


def mean_jaccard_at_k(retrieved, reference, k=10):
    if not retrieved:
        return 0.0

    scores = [jaccard_at_k(r, reference, k) for r in retrieved]
    return sum(scores) / len(scores)


def pairwise_model_agreement_at_k(results_by_model, k=10):
    model_names = sorted(results_by_model.keys())

    agreement = {}
    for i, model_a in enumerate(model_names):
        for model_b in model_names[i + 1:]:
            common_queries = set(results_by_model[model_a]) & set(
                results_by_model[model_b],
            )
            scores = [
                jaccard_at_k(
                    results_by_model[model_a][query],
                    results_by_model[model_b][query],
                    k,
                )
                for query in common_queries
            ]
            score = sum(scores) / len(scores) if scores else 0.0
            agreement[(model_a, model_b)] = score

    return agreement


def hit_rate_at_k(matches, relevant_app_ids_by_query, k=10):
    queries = [
        query for query in matches if query in relevant_app_ids_by_query
    ]
    if not queries:
        return 0.0

    hits = 0
    for query in queries:
        top_k = set(matches[query][:k])
        relevant = set(relevant_app_ids_by_query[query])
        if top_k & relevant:
            hits += 1

    return hits / len(queries)
