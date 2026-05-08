from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from deep_modeling import default_training_config, prepare_deep_learning_data, run_deep_experiment


BASE_MODEL_CONFIG = {
    "conv_channels": [32, 64, 128],
    "kernel_sizes": [11, 7, 5],
    "hidden_dim": 256,
    "input_dropout": 0.35,
    "head_dropout": 0.10,
}
BASE_TRAIN_OVERRIDES = {
    "batch_size": 32,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "grad_clip_norm": 1.0,
}


def narrow_trial_configs() -> List[Dict[str, object]]:
    return [
        {
            "config_id": "cfg01_best_tuned",
            "model_config": {**BASE_MODEL_CONFIG},
            "train_overrides": {**BASE_TRAIN_OVERRIDES},
        },
        {
            "config_id": "cfg02_no_clip",
            "model_config": {**BASE_MODEL_CONFIG},
            "train_overrides": {**BASE_TRAIN_OVERRIDES, "grad_clip_norm": None},
        },
        {
            "config_id": "cfg03_wd5e5",
            "model_config": {**BASE_MODEL_CONFIG},
            "train_overrides": {**BASE_TRAIN_OVERRIDES, "weight_decay": 5e-5},
        },
        {
            "config_id": "cfg04_inputdo30",
            "model_config": {**BASE_MODEL_CONFIG, "input_dropout": 0.30},
            "train_overrides": {**BASE_TRAIN_OVERRIDES},
        },
        {
            "config_id": "cfg05_headdo05",
            "model_config": {**BASE_MODEL_CONFIG, "head_dropout": 0.05},
            "train_overrides": {**BASE_TRAIN_OVERRIDES},
        },
        {
            "config_id": "cfg06_wider_alt",
            "model_config": {
                "conv_channels": [48, 96, 128],
                "kernel_sizes": [9, 7, 5],
                "hidden_dim": 256,
                "input_dropout": 0.25,
                "head_dropout": 0.10,
            },
            "train_overrides": {
                "batch_size": 32,
                "lr": 1e-3,
                "weight_decay": 5e-4,
                "grad_clip_norm": None,
            },
        },
    ]


def parse_seed_list(seed_text: str) -> List[int]:
    parts = [part.strip() for part in seed_text.split(",") if part.strip()]
    if not parts:
        raise ValueError("Seed list cannot be empty.")
    return [int(part) for part in parts]


def per_seed_row(config_id: str, seed: int, summary: Dict[str, object]) -> Dict[str, object]:
    return {
        "config_id": config_id,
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


def per_target_rows(config_id: str, seed: int, summary: Dict[str, object]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for split_name in ["val", "test"]:
        for target_name, metrics in summary["metrics"][split_name]["per_target"].items():
            rows.append(
                {
                    "config_id": config_id,
                    "seed": seed,
                    "split": split_name,
                    "target": target_name,
                    "rmse": float(metrics["rmse"]),
                    "mae": float(metrics["mae"]),
                    "r2": float(metrics["r2"]),
                }
            )
    return rows


def aggregate_results(per_seed_df: pd.DataFrame) -> pd.DataFrame:
    grouped = per_seed_df.groupby("config_id", as_index=False).agg(
        val_rmse_mean_avg=("val_rmse_mean", "mean"),
        val_rmse_mean_std=("val_rmse_mean", "std"),
        val_mae_mean_avg=("val_mae_mean", "mean"),
        val_r2_mean_avg=("val_r2_mean", "mean"),
        test_rmse_mean_avg=("test_rmse_mean", "mean"),
        test_rmse_mean_std=("test_rmse_mean", "std"),
        test_mae_mean_avg=("test_mae_mean", "mean"),
        test_r2_mean_avg=("test_r2_mean", "mean"),
        test_r2_mean_std=("test_r2_mean", "std"),
        best_epoch_avg=("best_epoch", "mean"),
        epochs_trained_avg=("epochs_trained", "mean"),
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


def aggregate_target_results(per_target_df: pd.DataFrame, selected_config_id: str) -> pd.DataFrame:
    selected = per_target_df.loc[per_target_df["config_id"] == selected_config_id].copy()
    grouped = selected.groupby(["split", "target"], as_index=False).agg(
        rmse_mean=("rmse", "mean"),
        rmse_std=("rmse", "std"),
        mae_mean=("mae", "mean"),
        mae_std=("mae", "std"),
        r2_mean=("r2", "mean"),
        r2_std=("r2", "std"),
        seed_count=("seed", "count"),
    )
    for col in ["rmse_std", "mae_std", "r2_std"]:
        grouped[col] = grouped[col].fillna(0.0)
    return grouped


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run narrow-range refinement around the current best CNN1D configuration with multiple random seeds."
    )
    parser.add_argument(
        "--data-npz",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "processed" / "water_quality_200_800.npz",
        help="Preprocessed base dataset.",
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
        help="Augmented training dataset used only for the training split.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "cnn1d_refined",
        help="Directory used to save refined tuning outputs.",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Maximum epochs per run.")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience.")
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,52,62,72,82",
        help="Comma-separated random seeds, for example 42,52,62,72,82.",
    )
    args = parser.parse_args()

    seeds = parse_seed_list(args.seeds)
    data_bundle = prepare_deep_learning_data(
        data_npz=args.data_npz.resolve(),
        split_csv=args.split_csv.resolve(),
        augmented_npz=args.augmented_npz.resolve(),
        use_augmentation=True,
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    per_seed_rows: List[Dict[str, object]] = []
    per_target_metric_rows: List[Dict[str, object]] = []
    for trial in narrow_trial_configs():
        config_id = str(trial["config_id"])
        for seed in seeds:
            training_config = default_training_config(seed=seed)
            training_config.update(trial["train_overrides"])
            training_config["epochs"] = args.epochs
            training_config["patience"] = args.patience
            run_dir = output_dir / config_id / f"seed_{seed}"
            summary = run_deep_experiment(
                model_type="cnn1d",
                model_config=trial["model_config"],
                training_config=training_config,
                data_bundle=data_bundle,
                output_dir=run_dir,
                artifact_mode="summary",
                extra_summary={"config_id": config_id, "refined_seed": seed},
            )
            per_seed_rows.append(per_seed_row(config_id=config_id, seed=seed, summary=summary))
            per_target_metric_rows.extend(per_target_rows(config_id=config_id, seed=seed, summary=summary))

    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_df.to_csv(output_dir / "cnn1d_refined_seed_runs.csv", index=False, encoding="utf-8-sig")

    config_df = aggregate_results(per_seed_df)
    config_df.to_csv(output_dir / "cnn1d_refined_config_summary.csv", index=False, encoding="utf-8-sig")

    per_target_df = pd.DataFrame(per_target_metric_rows)
    per_target_df.to_csv(output_dir / "cnn1d_refined_target_seed_runs.csv", index=False, encoding="utf-8-sig")

    best_row = config_df.iloc[0]
    best_config_id = str(best_row["config_id"])
    target_summary_df = aggregate_target_results(per_target_df, selected_config_id=best_config_id)
    target_summary_df.to_csv(output_dir / "cnn1d_refined_best_target_summary.csv", index=False, encoding="utf-8-sig")

    best_payload = {
        "selected_config_id": best_config_id,
        "seed_list": seeds,
        "selection_rule": "Sort by val_rmse_mean_avg, then val_rmse_mean_std, then test_rmse_mean_avg.",
        "model_config": json.loads(best_row["model_config"]),
        "training_config_template": json.loads(best_row["training_config"]),
        "aggregate_metrics": {
            "val_rmse_mean_avg": float(best_row["val_rmse_mean_avg"]),
            "val_rmse_mean_std": float(best_row["val_rmse_mean_std"]),
            "test_rmse_mean_avg": float(best_row["test_rmse_mean_avg"]),
            "test_rmse_mean_std": float(best_row["test_rmse_mean_std"]),
            "test_r2_mean_avg": float(best_row["test_r2_mean_avg"]),
            "test_r2_mean_std": float(best_row["test_r2_mean_std"]),
        },
    }
    (output_dir / "cnn1d_refined_best_config.json").write_text(
        json.dumps(best_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("CNN1D refinement complete.")
    print(config_df[["config_id", "val_rmse_mean_avg", "val_rmse_mean_std", "test_rmse_mean_avg", "test_r2_mean_avg"]].to_string(index=False))
    print(f"Best config: {best_config_id}")


if __name__ == "__main__":
    main()
