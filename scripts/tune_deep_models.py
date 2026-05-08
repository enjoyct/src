from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from deep_modeling import default_training_config, prepare_deep_learning_data, run_deep_experiment


def cnn1d_trial_space() -> List[Dict[str, object]]:
    model_space = {
        "conv_channels": [(32, 64, 96), (32, 64, 128), (48, 96, 128)],
        "kernel_sizes": [(7, 5, 3), (9, 7, 5), (11, 7, 5)],
        "hidden_dim": [128, 256],
        "input_dropout": [0.15, 0.25, 0.35],
        "head_dropout": [0.10, 0.20, 0.30],
    }
    train_space = {
        "batch_size": [16, 32],
        "lr": [3e-4, 5e-4, 1e-3],
        "weight_decay": [1e-5, 1e-4, 5e-4],
        "grad_clip_norm": [None, 1.0],
    }
    return build_trial_space(model_space=model_space, train_space=train_space)


def attention_trial_space() -> List[Dict[str, object]]:
    model_space = {
        "stem_channels": [(32, 64, 96), (32, 64, 128), (48, 96, 128)],
        "kernel_sizes": [(7, 5, 3), (9, 7, 5), (11, 7, 5)],
        "attention_heads": [4, 8],
        "attention_dropout": [0.10, 0.15, 0.20],
        "mlp_ratio": [2.0, 3.0],
        "head_hidden_dim": [128, 192],
        "input_dropout": [0.10, 0.15, 0.25],
        "head_dropout": [0.10, 0.20, 0.30],
    }
    train_space = {
        "batch_size": [16, 32],
        "lr": [3e-4, 5e-4, 1e-3],
        "weight_decay": [1e-5, 1e-4, 5e-4],
        "grad_clip_norm": [None, 1.0],
    }
    candidates = build_trial_space(model_space=model_space, train_space=train_space)
    return [
        trial
        for trial in candidates
        if int(trial["model_config"]["stem_channels"][-1]) % int(trial["model_config"]["attention_heads"]) == 0
    ]


def build_trial_space(model_space: Dict[str, List[object]], train_space: Dict[str, List[object]]) -> List[Dict[str, object]]:
    model_keys = list(model_space.keys())
    train_keys = list(train_space.keys())
    trials: List[Dict[str, object]] = []
    for model_values in itertools.product(*(model_space[key] for key in model_keys)):
        model_config = {key: value for key, value in zip(model_keys, model_values)}
        for train_values in itertools.product(*(train_space[key] for key in train_keys)):
            train_config = {key: value for key, value in zip(train_keys, train_values)}
            trials.append({"model_config": model_config, "train_overrides": train_config})
    return trials


def sample_trials(trials: List[Dict[str, object]], max_trials: int, seed: int) -> List[Dict[str, object]]:
    if max_trials >= len(trials):
        return trials
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(trials), size=max_trials, replace=False)
    return [trials[int(idx)] for idx in indices]


def serialize_trial(index: int, model_name: str, summary: Dict[str, object]) -> Dict[str, object]:
    return {
        "trial_index": index,
        "model": model_name,
        "best_epoch": summary["best_epoch"],
        "epochs_trained": summary["epochs_trained"],
        "val_rmse_mean": summary["metrics"]["val"]["aggregate"]["rmse_mean"],
        "val_mae_mean": summary["metrics"]["val"]["aggregate"]["mae_mean"],
        "val_r2_mean": summary["metrics"]["val"]["aggregate"]["r2_mean"],
        "test_rmse_mean": summary["metrics"]["test"]["aggregate"]["rmse_mean"],
        "test_mae_mean": summary["metrics"]["test"]["aggregate"]["mae_mean"],
        "test_r2_mean": summary["metrics"]["test"]["aggregate"]["r2_mean"],
        "training_config": json.dumps(summary["training_config"], ensure_ascii=False),
        "model_config": json.dumps(summary["model_config"], ensure_ascii=False),
    }


def tune_model_family(
    model_name: str,
    trials: List[Dict[str, object]],
    data_bundle: Dict[str, object],
    epochs: int,
    patience: int,
    base_seed: int,
    family_output_dir: Path,
) -> pd.DataFrame:
    family_output_dir.mkdir(parents=True, exist_ok=True)
    trial_rows: List[Dict[str, object]] = []

    for index, trial in enumerate(trials, start=1):
        training_config = default_training_config(seed=base_seed + index * 17)
        training_config.update(trial["train_overrides"])
        training_config["epochs"] = epochs
        training_config["patience"] = patience

        trial_dir = family_output_dir / f"trial_{index:03d}"
        summary = run_deep_experiment(
            model_type=model_name,
            model_config=trial["model_config"],
            training_config=training_config,
            data_bundle=data_bundle,
            output_dir=trial_dir,
            artifact_mode="summary",
            extra_summary={"trial_index": index},
        )
        trial_rows.append(serialize_trial(index=index, model_name=model_name, summary=summary))

    results_df = pd.DataFrame(trial_rows).sort_values(
        by=["val_rmse_mean", "test_rmse_mean", "test_r2_mean"],
        ascending=[True, True, False],
    ).reset_index(drop=True)
    results_df.to_csv(family_output_dir / f"{model_name}_tuning_results.csv", index=False, encoding="utf-8-sig")

    best_trial_dir = family_output_dir / "best_run"
    best_row = results_df.iloc[0]
    best_model_config = json.loads(best_row["model_config"])
    best_training_config = json.loads(best_row["training_config"])
    best_summary = run_deep_experiment(
        model_type=model_name,
        model_config=best_model_config,
        training_config=best_training_config,
        data_bundle=data_bundle,
        output_dir=best_trial_dir,
        artifact_mode="full",
        extra_summary={"selected_from_tuning": True, "selected_trial_index": int(best_row["trial_index"])},
    )
    (family_output_dir / f"{model_name}_best_config.json").write_text(
        json.dumps(
            {
                "selected_trial_index": int(best_row["trial_index"]),
                "model_config": best_summary["model_config"],
                "training_config": best_summary["training_config"],
                "best_val_rmse_mean": best_summary["metrics"]["val"]["aggregate"]["rmse_mean"],
                "best_test_rmse_mean": best_summary["metrics"]["test"]["aggregate"]["rmse_mean"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return results_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Systematically tune CNN1D and CNN1D+Attention models.")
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
        default=Path(__file__).resolve().parents[1] / "results" / "deep_tuning",
        help="Directory used to save tuning outputs.",
    )
    parser.add_argument("--max-trials-per-model", type=int, default=8, help="Maximum sampled trials per model family.")
    parser.add_argument("--epochs", type=int, default=80, help="Maximum epochs per tuning trial.")
    parser.add_argument("--patience", type=int, default=12, help="Early stopping patience for tuning trials.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed used to sample hyperparameter trials.")
    parser.add_argument("--disable-augmentation", action="store_true", help="Disable training-set augmentation during tuning.")
    args = parser.parse_args()

    data_bundle = prepare_deep_learning_data(
        data_npz=args.data_npz.resolve(),
        split_csv=args.split_csv.resolve(),
        augmented_npz=None if args.disable_augmentation else args.augmented_npz.resolve(),
        use_augmentation=not args.disable_augmentation,
    )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cnn1d_trials = sample_trials(cnn1d_trial_space(), max_trials=args.max_trials_per_model, seed=args.seed)
    attention_trials = sample_trials(attention_trial_space(), max_trials=args.max_trials_per_model, seed=args.seed + 97)

    cnn1d_results = tune_model_family(
        model_name="cnn1d",
        trials=cnn1d_trials,
        data_bundle=data_bundle,
        epochs=args.epochs,
        patience=args.patience,
        base_seed=args.seed,
        family_output_dir=output_dir / "cnn1d",
    )
    attention_results = tune_model_family(
        model_name="cnn1d_attention",
        trials=attention_trials,
        data_bundle=data_bundle,
        epochs=args.epochs,
        patience=args.patience,
        base_seed=args.seed + 503,
        family_output_dir=output_dir / "cnn1d_attention",
    )

    overview = pd.DataFrame(
        [
            {
                "model": "cnn1d",
                "best_trial": int(cnn1d_results.iloc[0]["trial_index"]),
                "best_val_rmse_mean": float(cnn1d_results.iloc[0]["val_rmse_mean"]),
                "best_test_rmse_mean": float(cnn1d_results.iloc[0]["test_rmse_mean"]),
                "best_test_r2_mean": float(cnn1d_results.iloc[0]["test_r2_mean"]),
            },
            {
                "model": "cnn1d_attention",
                "best_trial": int(attention_results.iloc[0]["trial_index"]),
                "best_val_rmse_mean": float(attention_results.iloc[0]["val_rmse_mean"]),
                "best_test_rmse_mean": float(attention_results.iloc[0]["test_rmse_mean"]),
                "best_test_r2_mean": float(attention_results.iloc[0]["test_r2_mean"]),
            },
        ]
    ).sort_values(by=["best_val_rmse_mean", "best_test_rmse_mean"]).reset_index(drop=True)
    overview.to_csv(output_dir / "deep_tuning_overview.csv", index=False, encoding="utf-8-sig")
    (output_dir / "deep_tuning_summary.json").write_text(
        json.dumps(
            {
                "used_augmentation": bool(data_bundle["used_augmentation"]),
                "train_original_count": int(data_bundle["train_original_count"]),
                "train_optimization_count": int(data_bundle["train_optimization_count"]),
                "val_count": int(data_bundle["val_count"]),
                "test_count": int(data_bundle["test_count"]),
                "max_trials_per_model": int(args.max_trials_per_model),
                "epochs": int(args.epochs),
                "patience": int(args.patience),
                "seed": int(args.seed),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("Deep tuning complete.")
    print(overview.to_string(index=False))


if __name__ == "__main__":
    main()
