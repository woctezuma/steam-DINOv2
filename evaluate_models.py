import argparse
from pathlib import Path

from src.data_utils import TOP_100_OUTPUT_FOLDER, load_data
from src.eval_utils import (
    match_statistics,
    normalize_matches,
    pairwise_model_agreement_summary_at_k,
    random_baseline_metrics_at_k,
    relevance_metrics_at_k,
)

DEFAULT_K = 10
DEFAULT_DATA_FOLDER = str(Path(__file__).parent / "data" / TOP_100_OUTPUT_FOLDER)


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return value


def nonnegative_int(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError("value must be a non-negative integer")
    return value


def load_model_results(data_folder=DEFAULT_DATA_FOLDER, model_names=None):
    if model_names is None:
        model_names = [
            path.stem
            for path in sorted(Path(data_folder).glob("dinov2_*.json"))
        ]

    results_by_model = {}
    for model_name in model_names:
        fname = Path(data_folder) / f"{model_name}.json"
        results_by_model[model_name] = normalize_matches(load_data(fname))

    return results_by_model


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate DINOv2 model agreement and retrieval relevance.",
    )
    parser.add_argument(
        "--data_folder",
        default=DEFAULT_DATA_FOLDER,
        help=f"Folder with per-model JSON results. (Default: {DEFAULT_DATA_FOLDER})",
    )
    parser.add_argument(
        "--k",
        type=positive_int,
        default=DEFAULT_K,
        help=f"Number of neighbors considered. (Default: {DEFAULT_K})",
    )
    parser.add_argument(
        "--relevance_file",
        help="Optional JSON mapping query appIDs to lists of relevant appIDs.",
    )
    parser.add_argument(
        "--baseline_samples",
        type=nonnegative_int,
        default=100,
        help="Random baseline repetitions when relevance labels are provided. (Default: 100)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random baseline seed. (Default: 0)",
    )
    params = parser.parse_args()

    results_by_model = load_model_results(params.data_folder)

    print(f"#models = {len(results_by_model)}")
    for model_name, matches in results_by_model.items():
        stats = match_statistics(matches)
        print(
            f"- {model_name}: #queries = {stats['queries']}, "
            f"#self-matches = {stats['self_matches']}, "
            f"neighbors/query = {stats['min_neighbors']}..{stats['max_neighbors']}",
        )

    agreement = pairwise_model_agreement_summary_at_k(results_by_model, k=params.k)

    print(f"\nPairwise mean Jaccard@{params.k} between models (self-matches excluded):")
    for (model_a, model_b), values in agreement.items():
        if values["common_queries"]:
            score = f"{values['score']:.3f}"
        else:
            score = "n/a"
        print(
            f"- {model_a} vs {model_b}: {score} "
            f"(#common queries = {values['common_queries']})",
        )

    if params.relevance_file:
        relevant = normalize_matches(load_data(params.relevance_file))
        print(f"\nRelevance metrics from {params.relevance_file}:")
        for model_name, matches in results_by_model.items():
            metrics = relevance_metrics_at_k(matches, relevant, k=params.k)
            print(
                f"- {model_name}: HitRate@{params.k} = {metrics['hit_rate']:.3f}, "
                f"Recall@{params.k} = {metrics['recall']:.3f} "
                f"(#labeled queries = {metrics['evaluated_queries']}/"
                f"{metrics['total_queries']})",
            )

        if params.baseline_samples:
            query_app_ids = {
                query
                for matches in results_by_model.values()
                for query in matches
            }
            candidate_app_ids = {
                app_id
                for matches in results_by_model.values()
                for similar in matches.values()
                for app_id in similar
            }
            candidate_app_ids.update(query_app_ids)
            candidate_app_ids.update(
                app_id for similar in relevant.values() for app_id in similar
            )
            baseline = random_baseline_metrics_at_k(
                query_app_ids,
                relevant,
                candidate_app_ids,
                k=params.k,
                samples=params.baseline_samples,
                seed=params.seed,
            )
            print(
                f"\nRandom baseline ({baseline['samples']} samples, "
                f"seed = {baseline['seed']}, "
                f"#candidates = {baseline['candidate_app_ids']}):",
            )
            print(
                f"- HitRate@{params.k} = {baseline['hit_rate']:.3f}, "
                f"Recall@{params.k} = {baseline['recall']:.3f} "
                f"(#labeled queries = {baseline['evaluated_queries']}/"
                f"{baseline['total_queries']})",
            )


if __name__ == "__main__":
    main()
