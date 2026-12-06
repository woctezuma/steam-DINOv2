import argparse
import json
from pathlib import Path

from src.data_utils import TOP_100_OUTPUT_FOLDER, load_data
from src.eval_utils import normalize_matches, pairwise_model_agreement_at_k

DEFAULT_K = 10
DEFAULT_DATA_FOLDER = str(Path(__file__).parent / "data" / TOP_100_OUTPUT_FOLDER)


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
        description="Quantitative comparison of DINOv2 models on top-100 matches.",
    )
    parser.add_argument(
        "--data_folder",
        default=DEFAULT_DATA_FOLDER,
        help=f"Folder with per-model JSON results. (Default: {DEFAULT_DATA_FOLDER})",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
        help=f"Number of neighbors considered. (Default: {DEFAULT_K})",
    )
    params = parser.parse_args()

    results_by_model = load_model_results(params.data_folder)

    print(f"#models = {len(results_by_model)}")
    for model_name, matches in results_by_model.items():
        print(f"- {model_name}: #queries = {len(matches)}")

    agreement = pairwise_model_agreement_at_k(results_by_model, k=params.k)

    print(f"\nPairwise mean Jaccard@{params.k} between models:")
    for (model_a, model_b), score in agreement.items():
        print(f"- {model_a} vs {model_b}: {score:.3f}")


if __name__ == "__main__":
    main()
