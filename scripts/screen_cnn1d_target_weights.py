from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from deep_modeling import prepare_deep_learning_data, run_deep_experiment


BEST_MODEL_CONFIG = {
    "conv_channels": [32, 64, 128],
    "kernel_sizes": [11, 7, 5],
    "hidden_dim": 256,
    "input_dropout": 0.35,
    "head_dropout": 0.05,
}
BASE_TRAINING_CONFIG = {
    "epochs": 100,
    "batch_size": 32,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "patience": 15,
    "grad_clip_norm": 1.0,
    "loss_name": "l1",
}


def parse_seed_list(seed_text: str) -> List[int]:
    parts = [part.strip() for part in seed_text.split(",") if part.strip()]
    if not parts:
        raise ValueError("Seed list cannot be empty.")
    return [int(part) for part in parts]


def weight_specs() -> List[Dict[str, object]]:
    return [
        {"weight_id": "equal_1_1_1", "target_weights": [1.0, 1.0, 1.0]},
        {"weight_id": "mild_1_1.2_1.3", "target_weights": [1.0, 1.2, 1.3]},
        {"weight_id": "balanced_0.9_1.2_1.4", "target_weights": [0.9, 1.2, 1.4]},
        {"weight_id": "near_strong_0.9_1.25_1.45", "target_weights": [0.9, 1.25, 1.45]},
        {"weight_id": "near_strong_0.85_1.25_1.5", "target_weights": [0.85, 1.25, 1.5]},
        {"weight_id": "near_strong_0.85_1.3_1.5", "target_weights": [0.85, 1.3, 1.5]},
        {"weight_id": "near_strong_0.8_1.25_1.5", "target_weights": [0.8, 1.25, 1.5]},
        {"weight_id": "strong_0.8_1.3_1.6", "target_weights": [0.8, 1.3, 1.6]},
        {"weight_id": "turbidity_focus_0.8_1.1_1.7", "target_weights": [0.8, 1.1, 1.7]},
    ]


def select_weight_specs(weight_ids_text: str) -> List[Dict[str, object]]:
    specs = weight_specs()
    if not weight_ids_text.strip():
        return specs

    requested_ids = [item.strip() for item in weight_ids_text.split(",") if item.strip()]
    if not requested_ids:
        raise ValueError("weight_ids cannot be empty after parsing.")

    spec_map = {spec["weight_id"]: spec for spec in specs}
    missing = [weight_id for weight_id in requested_ids if weight_id not in spec_map]
    if missing:
        raise ValueError(f"Unknown weight_id values: {missing}")

    return [spec_map[weight_id] for weight_id in requested_ids]


def run_weight_experiment(
    weight_spec: Dict[str, object],
    seed: int,
    data_npz: Path,
    split_csv: Path,
    augmented_npz: Path,
    output_dir: Path,
) -> Dict[str, object]:
    training_config = dict(BASE_TRAINING_CONFIG)
    training_config.update(weight_spec)
    training_config["seed"] = seed

    data_bundle = prepare_deep_learning_data(
        data_npz=data_npz.resolve(),
        split_csv=split_csv.resolve(),
        augmented_npz=augmented_npz.resolve(),
        use_augmentation=True,
    )
    summary = run_deep_experiment(
        model_type="cnn1d",
        model_config=BEST_MODEL_CONFIG,
        training_config=training_config,
        data_bundle=data_bundle,
        output_dir=output_dir / str(weight_spec["weight_id"]) / f"seed_{seed}",
        artifact_mode="summary",
        extra_summary={"weight_id": str(weight_spec["weight_id"])},
    )
    return {
        "weight_id": str(weight_spec["weight_id"]),
        "seed": seed,
        "best_epoch": int(summary["best_epoch"]),
        "epochs_trained": int(summary["epochs_trained"]),
        "val_rmse_mean": float(summary["metrics"]["val"]["aggregate"]["rmse_mean"]),
        "val_mae_mean": float(summary["metrics"]["val"]["aggregate"]["mae_mean"]),
        "val_r2_mean": float(summary["metrics"]["val"]["aggregate"]["r2_mean"]),
        "test_rmse_mean": float(summary["metrics"]["test"]["aggregate"]["rmse_mean"]),
        "test_mae_mean": float(summary["metrics"]["test"]["aggregate"]["mae_mean"]),
        "test_r2_mean": float(summary["metrics"]["test"]["aggregate"]["r2_mean"]),
        "training_config": json.dumps(summary["training_config"], ensure_ascii=False),
        "model_config": json.dumps(summary["model_config"], ensure_ascii=False),
    }


def aggregate_results(per_seed_df: pd.DataFrame) -> pd.DataFrame:
    grouped = per_seed_df.groupby("weight_id", as_index=False).agg(
        val_rmse_mean_avg=("val_rmse_mean", "mean"),
        val_rmse_mean_std=("val_rmse_mean", "std"),
        val_mae_mean_avg=("val_mae_mean", "mean"),
        val_r2_mean_avg=("val_r2_mean", "mean"),
        test_rmse_mean_avg=("test_rmse_mean", "mean"),
        test_rmse_mean_std=("test_rmse_mean", "std"),
        test_mae_mean_avg=("test_mae_mean", "mean"),
        test_r2_mean_avg=("test_r2_mean", "mean"),
        test_r2_mean_std=("test_r2_mean", "std"),
        seed_count=("seed", "count"),
        training_config=("training_config", "first"),
        model_config=("model_config", "first"),
    )
    for col in ["val_rmse_mean_std", "test_rmse_mean_std", "test_r2_mean_std"]:
        grouped[col] = grouped[col].fillna(0.0)
    return grouped.sort_values(
        by=["val_rmse_mean_avg", "val_rmse_mean_std", "test_rmse_mean_avg"],
        ascending=[True, True, True],
    ).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Screen target-weighted L1 losses for the current best CNN1D configuration.")
    parser.add_argument(
        "--data-npz",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "processed" / "water_quality_200_800.npz",
        help="Base dataset npz.",
    )
    parser.add_argument(
        "--split-csv",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "processed" / "splits" / "split_seed42.csv",
        help="Train/val/test split file.",
    )
    parser.add_argument(
        "--augmented-npz",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "processed" / "augmented" / "water_quality_200_800_augmented.npz",
        help="Augmented dataset npz.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "target_weight_screen",
        help="Directory used to save outputs.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,52,62",
        help="Comma-separated random seeds.",
    )
    parser.add_argument(
        "--weight-ids",
        type=str,
        default="",
        help="Optional comma-separated subset of weight_id values to run.",
    )
    args = parser.parse_args()

    seeds = parse_seed_list(args.seeds)
    selected_weight_specs = select_weight_specs(args.weight_ids)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    for weight_spec in selected_weight_specs:
        for seed in seeds:
            rows.append(
                run_weight_experiment(
                    weight_spec=weight_spec,
                    seed=seed,
                    data_npz=args.data_npz.resolve(),
                    split_csv=args.split_csv.resolve(),
                    augmented_npz=args.augmented_npz.resolve(),
                    output_dir=output_dir,
                )
            )

    per_seed_df = pd.DataFrame(rows)
    per_seed_df.to_csv(output_dir / "cnn1d_target_weight_per_seed.csv", index=False, encoding="utf-8-sig")

    aggregate_df = aggregate_results(per_seed_df)
    aggregate_df.to_csv(output_dir / "cnn1d_target_weight_summary.csv", index=False, encoding="utf-8-sig")

    best_row = aggregate_df.iloc[0].to_dict()
    (output_dir / "cnn1d_target_weight_best.json").write_text(
        json.dumps(best_row, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("CNN1D target-weight screening complete.")
    print(aggregate_df[["weight_id", "val_rmse_mean_avg", "test_rmse_mean_avg", "test_r2_mean_avg"]].to_string(index=False))


if __name__ == "__main__":
    main()
