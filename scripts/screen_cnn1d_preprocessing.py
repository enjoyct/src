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


def variant_paths(variant_root: Path, variant: str) -> Dict[str, Path]:
    root = variant_root / variant
    return {
        "data_npz": root / "water_quality_200_800.npz",
        "augmented_npz": root / "water_quality_200_800_augmented.npz",
    }


def run_variant(
    variant_root: Path,
    variant: str,
    split_csv: Path,
    output_dir: Path,
    training_config: Dict[str, object],
    model_config: Dict[str, object],
    use_augmentation: bool,
) -> Dict[str, object]:
    paths = variant_paths(variant_root, variant)
    data_bundle = prepare_deep_learning_data(
        data_npz=paths["data_npz"].resolve(),
        split_csv=split_csv.resolve(),
        augmented_npz=paths["augmented_npz"].resolve() if use_augmentation else None,
        use_augmentation=use_augmentation,
    )
    summary = run_deep_experiment(
        model_type="cnn1d",
        model_config=model_config,
        training_config=training_config,
        data_bundle=data_bundle,
        output_dir=output_dir / ("aug" if use_augmentation else "no_aug") / variant / f"seed_{training_config['seed']}",
        artifact_mode="summary",
        extra_summary={"preprocessing_variant": variant, "used_augmentation": use_augmentation},
    )
    return {
        "variant": variant,
        "used_augmentation": bool(use_augmentation),
        "seed": int(training_config["seed"]),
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
    grouped = per_seed_df.groupby(["used_augmentation", "variant"], as_index=False).agg(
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
    parser = argparse.ArgumentParser(description="Screen spectral preprocessing variants with the current best CNN1D configuration.")
    parser.add_argument(
        "--variant-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "processed" / "variants",
        help="Directory containing generated spectral variants.",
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
        default=Path(__file__).resolve().parents[1] / "results" / "preprocessing_screen",
        help="Directory used to save screening outputs.",
    )
    parser.add_argument(
        "--variants",
        type=str,
        default="raw,sg_smooth,snv,sg_smooth_snv,sg_first_derivative,sg_first_derivative_snv",
        help="Comma-separated variant names to evaluate.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42",
        help="Comma-separated random seeds.",
    )
    parser.add_argument(
        "--disable-augmentation",
        action="store_true",
        help="Evaluate without using augmented training samples.",
    )
    args = parser.parse_args()

    variants = [item.strip() for item in args.variants.split(",") if item.strip()]
    if not variants:
        raise ValueError("At least one variant must be provided.")
    seeds = parse_seed_list(args.seeds)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    for seed in seeds:
        training_config = dict(BEST_TRAINING_CONFIG)
        training_config["seed"] = seed
        for variant in variants:
            rows.append(
                run_variant(
                    variant_root=args.variant_root.resolve(),
                    variant=variant,
                    split_csv=args.split_csv.resolve(),
                    output_dir=output_dir,
                    training_config=training_config,
                    model_config=BEST_MODEL_CONFIG,
                    use_augmentation=not args.disable_augmentation,
                )
            )

    per_seed_df = pd.DataFrame(rows)
    per_seed_df.to_csv(output_dir / "cnn1d_preprocessing_screen_per_seed.csv", index=False, encoding="utf-8-sig")

    aggregate_df = aggregate_results(per_seed_df)
    aggregate_df.to_csv(output_dir / "cnn1d_preprocessing_screen.csv", index=False, encoding="utf-8-sig")

    best_row = aggregate_df.iloc[0].to_dict()
    (output_dir / "cnn1d_preprocessing_best.json").write_text(
        json.dumps(best_row, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("CNN1D preprocessing screening complete.")
    print(aggregate_df[["used_augmentation", "variant", "val_rmse_mean_avg", "test_rmse_mean_avg", "test_r2_mean_avg"]].to_string(index=False))


if __name__ == "__main__":
    main()
