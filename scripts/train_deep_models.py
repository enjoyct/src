from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from deep_modeling import default_model_configs, default_training_config, prepare_deep_learning_data, run_deep_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CNN1D and CNN1D+Attention models for water-quality prediction.")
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
        default=Path(__file__).resolve().parents[1] / "results" / "deep_learning",
        help="Directory used to save model outputs.",
    )
    parser.add_argument("--epochs", type=int, default=120, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay.")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--grad-clip-norm", type=float, default=None, help="Optional gradient clipping norm.")
    parser.add_argument("--disable-augmentation", action="store_true", help="Train deep models only on the original training split.")
    args = parser.parse_args()

    data_bundle = prepare_deep_learning_data(
        data_npz=args.data_npz.resolve(),
        split_csv=args.split_csv.resolve(),
        augmented_npz=None if args.disable_augmentation else args.augmented_npz.resolve(),
        use_augmentation=not args.disable_augmentation,
    )

    model_configs = default_model_configs()
    training_config = default_training_config(seed=args.seed)
    training_config.update(
        {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "patience": args.patience,
            "seed": args.seed,
            "grad_clip_norm": args.grad_clip_norm,
        }
    )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cnn1d_summary = run_deep_experiment(
        model_type="cnn1d",
        model_config=model_configs["cnn1d"],
        training_config=training_config,
        data_bundle=data_bundle,
        output_dir=output_dir,
        artifact_mode="full",
    )
    cnn_attn_summary = run_deep_experiment(
        model_type="cnn1d_attention",
        model_config=model_configs["cnn1d_attention"],
        training_config=training_config,
        data_bundle=data_bundle,
        output_dir=output_dir,
        artifact_mode="full",
    )

    leaderboard = pd.DataFrame(
        [
            {
                "model": "cnn1d",
                "val_rmse_mean": cnn1d_summary["metrics"]["val"]["aggregate"]["rmse_mean"],
                "test_rmse_mean": cnn1d_summary["metrics"]["test"]["aggregate"]["rmse_mean"],
                "test_r2_mean": cnn1d_summary["metrics"]["test"]["aggregate"]["r2_mean"],
            },
            {
                "model": "cnn1d_attention",
                "val_rmse_mean": cnn_attn_summary["metrics"]["val"]["aggregate"]["rmse_mean"],
                "test_rmse_mean": cnn_attn_summary["metrics"]["test"]["aggregate"]["rmse_mean"],
                "test_r2_mean": cnn_attn_summary["metrics"]["test"]["aggregate"]["r2_mean"],
            },
        ]
    ).sort_values(by=["val_rmse_mean", "test_rmse_mean"]).reset_index(drop=True)
    leaderboard.to_csv(output_dir / "deep_learning_leaderboard.csv", index=False, encoding="utf-8-sig")

    overview = {
        "device": cnn1d_summary["device"],
        "used_augmentation": data_bundle["used_augmentation"],
        "train_original_count": data_bundle["train_original_count"],
        "val_count": data_bundle["val_count"],
        "test_count": data_bundle["test_count"],
        "train_optimization_count": data_bundle["train_optimization_count"],
    }
    (output_dir / "deep_learning_overview.json").write_text(
        json.dumps(overview, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Deep learning model training complete.")
    print(leaderboard.to_string(index=False))


if __name__ == "__main__":
    main()
