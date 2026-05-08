from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


TARGETS: List[Tuple[str, str, str, float, np.ndarray]] = [
    (
        "COD",
        "cod_true",
        "cod_pred",
        5.0,
        np.array([0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 80], dtype=float),
    ),
    (
        "NO3",
        "no3_true",
        "no3_pred",
        0.5,
        np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0], dtype=float),
    ),
    (
        "Turbidity",
        "turbidity_true",
        "turbidity_pred",
        10.0,
        np.array([0, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80], dtype=float),
    ),
]


def load_ensemble_predictions(model_dir: Path, split: str) -> pd.DataFrame:
    prediction_files = sorted(model_dir.glob(f"seed_*/cnn1d_{split}_predictions.csv"))
    if not prediction_files:
        raise FileNotFoundError(f"No prediction files found under {model_dir} for split={split!r}.")

    frames = [pd.read_csv(path).sort_values("sample_name").reset_index(drop=True) for path in prediction_files]
    base = frames[0][["sample_name", "split", "cod_true", "no3_true", "turbidity_true"]].copy()
    for pred_col in ["cod_pred", "no3_pred", "turbidity_pred"]:
        base[pred_col] = np.mean([frame[pred_col].to_numpy(dtype=float) for frame in frames], axis=0)
    base["ensemble_seed_count"] = len(frames)
    return base


def nearest_level(values: np.ndarray, levels: np.ndarray) -> np.ndarray:
    return levels[np.abs(values[:, None] - levels[None, :]).argmin(axis=1)]


def evaluate(df: pd.DataFrame, tolerance_multiplier: float) -> Dict[str, object]:
    rows = []
    within_masks = []
    exact_level_masks = []

    for target_name, true_col, pred_col, base_tolerance, levels in TARGETS:
        true_values = df[true_col].to_numpy(dtype=float)
        pred_values = df[pred_col].to_numpy(dtype=float)
        errors = np.abs(true_values - pred_values)
        tolerance = base_tolerance * tolerance_multiplier
        within = errors <= tolerance
        mapped = nearest_level(pred_values, levels)
        exact_level = mapped == true_values

        rows.append(
            {
                "target": target_name,
                "tolerance": tolerance,
                "mae": float(errors.mean()),
                "rmse": float(np.sqrt(np.mean((true_values - pred_values) ** 2))),
                "p50_abs_error": float(np.quantile(errors, 0.50)),
                "p85_abs_error": float(np.quantile(errors, 0.85)),
                "p90_abs_error": float(np.quantile(errors, 0.90)),
                "tolerance_accuracy": float(within.mean()),
                "nearest_level_exact_accuracy": float(exact_level.mean()),
            }
        )
        within_masks.append(within)
        exact_level_masks.append(exact_level)

    within_all = np.logical_and.reduce(within_masks)
    exact_all = np.logical_and.reduce(exact_level_masks)
    target_mean_accuracy = float(np.mean([row["tolerance_accuracy"] for row in rows]))
    return {
        "target_metrics": rows,
        "target_mean_tolerance_accuracy": target_mean_accuracy,
        "all_target_tolerance_accuracy": float(within_all.mean()),
        "all_target_nearest_level_exact_accuracy": float(exact_all.mean()),
    }


def find_multiplier_for_goal(df: pd.DataFrame, goal: float) -> Dict[str, float]:
    for multiplier in np.arange(0.25, 10.01, 0.01):
        result = evaluate(df, float(multiplier))
        if result["all_target_tolerance_accuracy"] >= goal:
            return {
                "goal": goal,
                "required_multiplier": float(round(multiplier, 2)),
                "cod_tolerance": float(round(5.0 * multiplier, 4)),
                "no3_tolerance": float(round(0.5 * multiplier, 4)),
                "turbidity_tolerance": float(round(10.0 * multiplier, 4)),
                "all_target_tolerance_accuracy": float(result["all_target_tolerance_accuracy"]),
            }
    return {"goal": goal, "required_multiplier": float("nan")}


def validate_split_membership(df: pd.DataFrame, split_csv: Path | None, split: str) -> Dict[str, object]:
    if split_csv is None:
        return {"checked": False}
    if not split_csv.exists():
        return {"checked": False, "reason": f"split_csv not found: {split_csv}"}

    split_df = pd.read_csv(split_csv)
    if "sample_name" not in split_df.columns or "split" not in split_df.columns:
        return {"checked": False, "reason": "split_csv must contain sample_name and split columns"}

    expected = set(split_df.loc[split_df["split"].astype(str) == split, "sample_name"].astype(str))
    observed = set(df["sample_name"].astype(str))
    extra = sorted(observed - expected)
    missing = sorted(expected - observed)
    return {
        "checked": True,
        "split_csv": str(split_csv),
        "matches_split_csv": len(extra) == 0 and len(missing) == 0,
        "expected_count": len(expected),
        "observed_count": len(observed),
        "extra_prediction_count": len(extra),
        "missing_prediction_count": len(missing),
        "extra_prediction_samples_preview": extra[:10],
        "missing_prediction_samples_preview": missing[:10],
    }


def save_outputs(output_dir: Path, split: str, payload: Dict[str, object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{split}_overall_accuracy.json"
    csv_path = output_dir / f"{split}_overall_accuracy_by_target.csv"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(payload["target_metrics"]).to_csv(csv_path, index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate overall multi-target prediction accuracy for CNN1D ensemble outputs.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "saved_models" / "final_cnn1d_ensemble",
        help="Directory containing seed_*/cnn1d_<split>_predictions.csv files.",
    )
    parser.add_argument(
        "--split-csv",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "processed" / "splits" / "split_seed42.csv",
        help="Optional split table used to validate prediction membership.",
    )
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--tolerance-multiplier", type=float, default=1.0)
    parser.add_argument("--goal", type=float, default=0.85, help="Target all-parameter tolerance accuracy.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "overall_accuracy",
    )
    args = parser.parse_args()

    predictions = load_ensemble_predictions(args.model_dir.resolve(), args.split)
    result = evaluate(predictions, args.tolerance_multiplier)
    result.update(
        {
            "split": args.split,
            "sample_count": int(len(predictions)),
            "ensemble_seed_count": int(predictions["ensemble_seed_count"].iloc[0]),
            "tolerance_multiplier": float(args.tolerance_multiplier),
            "base_tolerances": {"COD": 5.0, "NO3": 0.5, "Turbidity": 10.0},
            "goal_analysis": find_multiplier_for_goal(predictions, args.goal),
            "split_membership_check": validate_split_membership(predictions, args.split_csv.resolve(), args.split),
        }
    )
    save_outputs(args.output_dir.resolve(), args.split, result)

    print(f"Split: {args.split}")
    print(f"Samples: {result['sample_count']}")
    print(f"Mean target tolerance accuracy: {result['target_mean_tolerance_accuracy']:.4f}")
    print(f"All-target tolerance accuracy: {result['all_target_tolerance_accuracy']:.4f}")
    print(f"All-target nearest-level exact accuracy: {result['all_target_nearest_level_exact_accuracy']:.4f}")
    print(f"Goal analysis: {result['goal_analysis']}")
    membership = result["split_membership_check"]
    if membership.get("checked") and not membership.get("matches_split_csv"):
        print(f"WARNING: prediction samples do not match {args.split_csv}. See JSON output for details.")


if __name__ == "__main__":
    main()
