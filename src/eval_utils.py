import random


def normalize_matches(matches):
    return {
        int(query): [int(app_id) for app_id in similar]
        for query, similar in matches.items()
    }


def match_statistics(matches):
    lengths = [len(similar) for similar in matches.values()]
    return {
        "queries": len(matches),
        "self_matches": sum(
            query in similar for query, similar in matches.items()
        ),
        "min_neighbors": min(lengths, default=0),
        "max_neighbors": max(lengths, default=0),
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


def _without_query(app_ids, query):
    return [app_id for app_id in app_ids if app_id != query]


def pairwise_model_agreement_summary_at_k(results_by_model, k=10):
    model_names = sorted(results_by_model.keys())
    summary = {}

    for i, model_a in enumerate(model_names):
        for model_b in model_names[i + 1:]:
            common_queries = sorted(
                set(results_by_model[model_a]) & set(results_by_model[model_b]),
            )
            scores = [
                jaccard_at_k(
                    _without_query(results_by_model[model_a][query], query),
                    _without_query(results_by_model[model_b][query], query),
                    k,
                )
                for query in common_queries
            ]
            summary[(model_a, model_b)] = {
                "score": sum(scores) / len(scores) if scores else 0.0,
                "common_queries": len(common_queries),
            }

    return summary


def pairwise_model_agreement_at_k(results_by_model, k=10):
    summary = pairwise_model_agreement_summary_at_k(results_by_model, k)
    return {pair: values["score"] for pair, values in summary.items()}


def relevance_metrics_at_k(matches, relevant_app_ids_by_query, k=10):
    evaluations = []
    common_queries = sorted(set(matches) & set(relevant_app_ids_by_query))

    for query in common_queries:
        relevant = set(relevant_app_ids_by_query[query]) - {query}
        if not relevant:
            continue
        top_k = set(_without_query(matches[query], query)[:k])
        evaluations.append((top_k, relevant))

    if not evaluations:
        return {
            "hit_rate": 0.0,
            "recall": 0.0,
            "evaluated_queries": 0,
            "total_queries": len(matches),
        }

    hit_rate = sum(bool(top_k & relevant) for top_k, relevant in evaluations)
    hit_rate /= len(evaluations)
    recall = sum(
        len(top_k & relevant) / len(relevant)
        for top_k, relevant in evaluations
    ) / len(evaluations)

    return {
        "hit_rate": hit_rate,
        "recall": recall,
        "evaluated_queries": len(evaluations),
        "total_queries": len(matches),
    }


def random_baseline_metrics_at_k(
    query_app_ids,
    relevant_app_ids_by_query,
    candidate_app_ids,
    k=10,
    samples=100,
    seed=0,
):
    query_app_ids = sorted(set(query_app_ids))
    candidate_app_ids = sorted(set(candidate_app_ids))
    labeled_queries = []

    for query in query_app_ids:
        if query not in relevant_app_ids_by_query:
            continue
        relevant = set(relevant_app_ids_by_query[query]) - {query}
        if relevant:
            labeled_queries.append((query, relevant))

    result = {
        "hit_rate": 0.0,
        "recall": 0.0,
        "evaluated_queries": len(labeled_queries),
        "total_queries": len(query_app_ids),
        "candidate_app_ids": len(candidate_app_ids),
        "samples": samples,
        "seed": seed,
    }
    if not labeled_queries or samples < 1:
        return result

    rng = random.Random(seed)
    pools = {
        query: [app_id for app_id in candidate_app_ids if app_id != query]
        for query, _ in labeled_queries
    }
    hits = 0
    recall = 0.0

    for _ in range(samples):
        for query, relevant in labeled_queries:
            pool = pools[query]
            top_k = set(rng.sample(pool, min(k, len(pool))))
            hits += bool(top_k & relevant)
            recall += len(top_k & relevant) / len(relevant)

    comparisons = samples * len(labeled_queries)
    result["hit_rate"] = hits / comparisons
    result["recall"] = recall / comparisons
    return result


def hit_rate_at_k(matches, relevant_app_ids_by_query, k=10):
    return relevance_metrics_at_k(
        matches,
        relevant_app_ids_by_query,
        k,
    )["hit_rate"]


def recall_at_k(matches, relevant_app_ids_by_query, k=10):
    return relevance_metrics_at_k(
        matches,
        relevant_app_ids_by_query,
        k,
    )["recall"]
