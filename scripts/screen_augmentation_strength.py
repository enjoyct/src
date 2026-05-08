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
BEST_TRAINING_CONFIG = {
    "epochs": 100,
    "batch_size": 32,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "patience": 15,
    "seed": 42,
    "grad_clip_norm": 1.0,
}


def parse_seed_list(seed_text: str) -> List[int]:
    parts = [part.strip() for part in seed_text.split(",") if part.strip()]
    if not parts:
        raise ValueError("Seed list cannot be empty.")
    return [int(part) for part in parts]


def parse_aug_specs(spec_text: str) -> List[Dict[str, str]]:
    specs: List[Dict[str, str]] = []
    for item in [part.strip() for part in spec_text.split(",") if part.strip()]:
        if "=" not in item:
            raise ValueError(f"Invalid augmentation spec: {item}. Expected name=path.")
        name, path_text = item.split("=", 1)
        specs.append({"name": name.strip(), "path": path_text.strip()})
    if not specs:
        raise ValueError("At least one augmentation spec must be provided.")
    return specs


def run_augmented_experiment(
    data_npz: Path,
    augmented_npz: Path,
    split_csv: Path,
    output_dir: Path,
    aug_name: str,
    seed: int,
) -> Dict[str, object]:
    training_config = dict(BEST_TRAINING_CONFIG)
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
        output_dir=output_dir / aug_name / f"seed_{seed}",
        artifact_mode="summary",
        extra_summary={"augmentation_name": aug_name},
    )
    return {
        "augmentation_name": aug_name,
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
    grouped = per_seed_df.groupby("augmentation_name", as_index=False).agg(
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
    parser = argparse.ArgumentParser(description="Screen augmentation strength settings with the current best CNN1D configuration.")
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
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "augmentation_screen",
        help="Directory used to save screening outputs.",
    )
    parser.add_argument(
        "--aug-specs",
        type=str,
        required=True,
        help="Comma-separated list like current=processed/augmented/water_quality_200_800_augmented.npz,light=processed/augmented_light/water_quality_200_800_augmented.npz",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,52,62",
        help="Comma-separated random seeds.",
    )
    args = parser.parse_args()

    specs = parse_aug_specs(args.aug_specs)
    seeds = parse_seed_list(args.seeds)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    for spec in specs:
        for seed in seeds:
            rows.append(
                run_augmented_experiment(
                    data_npz=args.data_npz.resolve(),
                    augmented_npz=Path(spec["path"]),
                    split_csv=args.split_csv.resolve(),
                    output_dir=output_dir,
                    aug_name=spec["name"],
                    seed=seed,
                )
            )

    per_seed_df = pd.DataFrame(rows)
    per_seed_df.to_csv(output_dir / "augmentation_screen_per_seed.csv", index=False, encoding="utf-8-sig")

    aggregate_df = aggregate_results(per_seed_df)
    aggregate_df.to_csv(output_dir / "augmentation_screen_summary.csv", index=False, encoding="utf-8-sig")

    best_row = aggregate_df.iloc[0].to_dict()
    (output_dir / "augmentation_screen_best.json").write_text(
        json.dumps(best_row, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Augmentation strength screening complete.")
    print(aggregate_df[["augmentation_name", "val_rmse_mean_avg", "test_rmse_mean_avg", "test_r2_mean_avg"]].to_string(index=False))


if __name__ == "__main__":
    main()
