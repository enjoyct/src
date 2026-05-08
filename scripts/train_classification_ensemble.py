from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from classification_modeling import prepare_classification_data, run_classification_experiment


DEFAULT_MODEL_CONFIG = {
    "conv_channels": [32, 64, 128],
    "kernel_sizes": [11, 7, 5],
    "hidden_dim": 256,
    "input_dropout": 0.35,
    "head_dropout": 0.10,
}
DEFAULT_TRAINING_CONFIG = {
    "epochs": 160,
    "batch_size": 32,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "patience": 24,
    "grad_clip_norm": 1.0,
    "target_weights": [1.0, 1.1, 1.35],
    "use_class_weights": True,
}


def parse_seed_list(text: str) -> List[int]:
    seeds = [int(part.strip()) for part in text.split(",") if part.strip()]
    if not seeds:
        raise ValueError("At least one seed is required.")
    return seeds


def ensemble_predictions(model_dir: Path, split: str, seeds: List[int]) -> pd.DataFrame:
    frames = []
    for seed in seeds:
        path = model_dir / f"seed_{seed}" / f"cnn1d_classifier_{split}_predictions.csv"
        frames.append(pd.read_csv(path).sort_values("sample_name").reset_index(drop=True))
    base = frames[0][["sample_name", "split"]].copy()

    target_prefixes = ["cod", "no3", "turbidity"]
    for prefix in target_prefixes:
        base[f"{prefix}_true_code"] = frames[0][f"{prefix}_true_code"]
        base[f"{prefix}_true_value"] = frames[0][f"{prefix}_true_value"]
        # Majority vote over predicted codes; confidence tie-breaker uses first mode from pandas.
        pred_table = pd.concat([frame[f"{prefix}_pred_code"] for frame in frames], axis=1)
        base[f"{prefix}_pred_code"] = pred_table.mode(axis=1)[0]
        value_lookup = (
            frames[0][[f"{prefix}_true_code", f"{prefix}_true_value"]]
            .drop_duplicates()
            .set_index(f"{prefix}_true_code")[f"{prefix}_true_value"]
            .to_dict()
        )
        # Include labels absent from this split by reading each seed prediction table.
        for frame in frames:
            value_lookup.update(
                frame[[f"{prefix}_pred_code", f"{prefix}_pred_value"]]
                .drop_duplicates()
                .set_index(f"{prefix}_pred_code")[f"{prefix}_pred_value"]
                .to_dict()
            )
        base[f"{prefix}_pred_value"] = base[f"{prefix}_pred_code"].map(value_lookup)
        base[f"{prefix}_correct"] = base[f"{prefix}_pred_code"] == base[f"{prefix}_true_code"]
    base["all_correct"] = base[[f"{prefix}_correct" for prefix in target_prefixes]].all(axis=1)
    return base


def summarize_prediction_frame(frame: pd.DataFrame) -> Dict[str, object]:
    metrics: Dict[str, object] = {"per_target": {}, "aggregate": {}}
    accuracies = []
    for target, prefix in [("COD", "cod"), ("NO3", "no3"), ("Turbidity", "turbidity")]:
        correct = frame[f"{prefix}_correct"].astype(bool)
        acc = float(correct.mean())
        accuracies.append(acc)
        metrics["per_target"][target] = {
            "accuracy": acc,
            "correct": int(correct.sum()),
            "count": int(len(correct)),
        }
    metrics["aggregate"] = {
        "mean_accuracy": float(np.mean(accuracies)),
        "all_target_accuracy": float(frame["all_correct"].astype(bool).mean()),
    }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export a CNN1D multi-task classification ensemble.")
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--data-npz", type=Path, default=root / "processed" / "water_quality_200_800.npz")
    parser.add_argument("--split-csv", type=Path, default=root / "processed" / "splits_balanced" / "split_seed2026.csv")
    parser.add_argument("--label-mapping-csv", type=Path, default=root / "processed" / "label_mapping.csv")
    parser.add_argument("--augmented-npz", type=Path, default=root / "processed" / "augmented" / "water_quality_200_800_augmented.npz")
    parser.add_argument("--disable-augmentation", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=root / "saved_models" / "final_cnn1d_classification_ensemble")
    parser.add_argument("--summary-dir", type=Path, default=root / "results" / "classification_final")
    parser.add_argument("--seeds", type=str, default="42,52,62,72,82")
    parser.add_argument("--epochs", type=int, default=DEFAULT_TRAINING_CONFIG["epochs"])
    parser.add_argument("--patience", type=int, default=DEFAULT_TRAINING_CONFIG["patience"])
    parser.add_argument("--target-weights", type=str, default="1.0,1.1,1.35")
    parser.add_argument("--disable-class-weights", action="store_true")
    args = parser.parse_args()

    seeds = parse_seed_list(args.seeds)
    target_weights = [float(part.strip()) for part in args.target_weights.split(",") if part.strip()]
    if len(target_weights) != 3:
        raise ValueError("--target-weights must contain exactly three values.")

    model_config = dict(DEFAULT_MODEL_CONFIG)
    training_template = dict(DEFAULT_TRAINING_CONFIG)
    training_template["epochs"] = int(args.epochs)
    training_template["patience"] = int(args.patience)
    training_template["target_weights"] = target_weights
    training_template["use_class_weights"] = not args.disable_class_weights

    data_bundle = prepare_classification_data(
        data_npz=args.data_npz.resolve(),
        split_csv=args.split_csv.resolve(),
        label_mapping_csv=args.label_mapping_csv.resolve(),
        augmented_npz=None if args.disable_augmentation else args.augmented_npz.resolve(),
        use_augmentation=not args.disable_augmentation,
    )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_rows = []
    for seed in seeds:
        training_config = dict(training_template)
        training_config["seed"] = seed
        summary = run_classification_experiment(
            model_config=model_config,
            training_config=training_config,
            data_bundle=data_bundle,
            output_dir=output_dir / f"seed_{seed}",
            artifact_mode="full",
            extra_summary={"exported_seed": seed},
        )
        row = {"seed": seed, "best_epoch": summary["best_epoch"], "epochs_trained": summary["epochs_trained"]}
        for split_name in ["val", "test"]:
            aggregate = summary["metrics"][split_name]["aggregate"]
            row[f"{split_name}_mean_accuracy"] = aggregate["mean_accuracy"]
            row[f"{split_name}_all_target_accuracy"] = aggregate["all_target_accuracy"]
            for target, values in summary["metrics"][split_name]["per_target"].items():
                row[f"{split_name}_{target}_accuracy"] = values["accuracy"]
        seed_rows.append(row)

    summary_dir = args.summary_dir.resolve()
    summary_dir.mkdir(parents=True, exist_ok=True)
    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(summary_dir / "cnn1d_classifier_seed_runs.csv", index=False, encoding="utf-8-sig")

    ensemble_metrics: Dict[str, object] = {}
    for split_name in ["train", "val", "test"]:
        frame = ensemble_predictions(output_dir, split_name, seeds)
        frame.to_csv(summary_dir / f"cnn1d_classifier_ensemble_{split_name}_predictions.csv", index=False, encoding="utf-8-sig")
        ensemble_metrics[split_name] = summarize_prediction_frame(frame)

    metadata = {
        "model_type": "cnn1d_multitask_classifier_ensemble",
        "display_name": "CNN1D 多参数等级预测 Ensemble",
        "seeds": seeds,
        "model_config": model_config,
        "training_config_template": training_template,
        "data_npz": str(args.data_npz.resolve()),
        "split_csv": str(args.split_csv.resolve()),
        "label_mapping_csv": str(args.label_mapping_csv.resolve()),
        "augmented_npz": str(args.augmented_npz.resolve()),
        "use_augmentation": not args.disable_augmentation,
        "label_schema": data_bundle["schema"]["class_codes"],
        "class_values": data_bundle["schema"]["class_values"],
        "x_stats_source": "Each seed directory contains standardization_stats.npz.",
        "ensemble_metrics": ensemble_metrics,
    }
    (output_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    (summary_dir / "classification_ensemble_summary.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("CNN1D classification ensemble training complete.")
    print(seed_df[["seed", "val_mean_accuracy", "test_mean_accuracy", "test_all_target_accuracy"]].to_string(index=False))
    print("Ensemble test metrics:")
    print(json.dumps(ensemble_metrics["test"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
