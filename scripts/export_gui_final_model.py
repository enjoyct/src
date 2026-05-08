from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from deep_modeling import prepare_deep_learning_data, run_deep_experiment


DEFAULT_SEEDS = [42, 52, 62, 72, 82]


def parse_seed_list(seed_text: str) -> List[int]:
    parts = [part.strip() for part in seed_text.split(",") if part.strip()]
    if not parts:
        raise ValueError("Seed list cannot be empty.")
    return [int(part) for part in parts]


def load_final_config(config_path: Path) -> Dict[str, object]:
    return json.loads(config_path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the current final CNN1D ensemble for GUI inference.")
    parser.add_argument(
        "--config-json",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "final_summary" / "final_cnn1d_config.json",
        help="JSON file describing the final CNN1D model and training settings.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "saved_models" / "final_cnn1d_weighted_l1_ensemble",
        help="Directory used to save GUI-ready ensemble artifacts.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,52,62,72,82",
        help="Comma-separated random seeds used to export the ensemble.",
    )
    args = parser.parse_args()

    final_config = load_final_config(args.config_json.resolve())
    model_config = dict(final_config["model_config"])
    base_training_config = dict(final_config["training_config"])
    data_config = dict(final_config["data_config"])

    seeds = parse_seed_list(args.seeds)
    data_bundle = prepare_deep_learning_data(
        data_npz=(Path(data_config["data_npz"]).resolve()),
        split_csv=(Path(data_config["split_csv"]).resolve()),
        augmented_npz=(Path(data_config["augmented_npz"]).resolve()),
        use_augmentation=True,
    )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        training_config = dict(base_training_config)
        training_config["seed"] = seed
        run_deep_experiment(
            model_type="cnn1d",
            model_config=model_config,
            training_config=training_config,
            data_bundle=data_bundle,
            output_dir=output_dir / f"seed_{seed}",
            artifact_mode="full",
            extra_summary={
                "export_purpose": "gui_inference",
                "result_basis": str(final_config.get("result_basis", "")),
                "exported_seed": seed,
            },
        )

    metadata = {
        "model_type": "cnn1d_ensemble",
        "display_name": "CNN1D Weighted-L1 5-Seed Ensemble",
        "result_basis": final_config.get("result_basis", "weighted_l1_target_weight_5seed_mean"),
        "seeds": seeds,
        "model_config": model_config,
        "training_config_template": base_training_config,
        "data_npz": str(Path(data_config["data_npz"]).resolve()),
        "split_csv": str(Path(data_config["split_csv"]).resolve()),
        "augmented_npz": str(Path(data_config["augmented_npz"]).resolve()),
        "notes": [
            "Exported for GUI inference.",
            "Predictions use ensemble mean over the listed seeds.",
            "Training used L1 loss with target_weights = [0.8, 1.25, 1.5].",
        ],
    }
    (output_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("GUI inference ensemble export complete.")
    print(f"Output directory: {output_dir}")
    print(f"Seeds: {seeds}")


if __name__ == "__main__":
    main()
