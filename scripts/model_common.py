from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TARGET_COLUMNS = ["cod_mg_L", "no3_mg_L", "turbidity_ntu"]
SPLIT_NAMES = ["train", "val", "test"]


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def load_split_table(split_csv: Path) -> pd.DataFrame:
    split_df = pd.read_csv(split_csv)
    required = {"sample_name", "split", *TARGET_COLUMNS}
    missing = required.difference(split_df.columns)
    if missing:
        raise ValueError(f"Missing required columns in split file: {sorted(missing)}")
    return split_df


def load_base_dataset(npz_path: Path, split_csv: Path) -> Dict[str, object]:
    data = np.load(npz_path, allow_pickle=True)
    split_df = load_split_table(split_csv)

    all_names = [str(name) for name in data["sample_names"]]
    name_to_idx = {name: idx for idx, name in enumerate(all_names)}
    missing = [name for name in split_df["sample_name"].astype(str) if name not in name_to_idx]
    if missing:
        raise ValueError(f"Split contains samples missing from npz: {missing[:5]}")

    ordered_names = split_df["sample_name"].astype(str).tolist()
    indices = [name_to_idx[name] for name in ordered_names]
    X = data["X"][indices].astype(np.float32)
    wavelengths = data["wavelengths"].astype(np.float32)
    y = split_df[TARGET_COLUMNS].to_numpy(dtype=np.float32)

    return {
        "X": X,
        "y": y,
        "wavelengths": wavelengths,
        "sample_names": np.array(ordered_names, dtype=object),
        "splits": split_df["split"].astype(str).to_numpy(dtype=object),
        "split_df": split_df,
    }


def split_indices(split_labels: np.ndarray) -> Dict[str, np.ndarray]:
    result: Dict[str, np.ndarray] = {}
    for split_name in SPLIT_NAMES:
        result[split_name] = np.where(split_labels == split_name)[0]
    return result


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    metrics: Dict[str, object] = {"per_target": {}, "aggregate": {}}
    rmse_values = []
    mae_values = []
    r2_values = []

    for idx, target in enumerate(TARGET_COLUMNS):
        true_col = y_true[:, idx]
        pred_col = y_pred[:, idx]
        rmse = float(np.sqrt(mean_squared_error(true_col, pred_col)))
        mae = float(mean_absolute_error(true_col, pred_col))
        r2 = float(r2_score(true_col, pred_col))
        rmse_values.append(rmse)
        mae_values.append(mae)
        r2_values.append(r2)
        metrics["per_target"][target] = {"rmse": rmse, "mae": mae, "r2": r2}

    metrics["aggregate"] = {
        "rmse_mean": float(np.mean(rmse_values)),
        "mae_mean": float(np.mean(mae_values)),
        "r2_mean": float(np.mean(r2_values)),
    }
    return metrics


def save_predictions(path: Path, sample_names: Iterable[str], split_names: Iterable[str], y_true: np.ndarray, y_pred: np.ndarray) -> None:
    ensure_parent(path)
    df = pd.DataFrame(
        {
            "sample_name": list(sample_names),
            "split": list(split_names),
            "cod_true": y_true[:, 0],
            "cod_pred": y_pred[:, 0],
            "no3_true": y_true[:, 1],
            "no3_pred": y_pred[:, 1],
            "turbidity_true": y_true[:, 2],
            "turbidity_pred": y_pred[:, 2],
        }
    )
    df.to_csv(path, index=False, encoding="utf-8-sig")


def save_json(path: Path, payload: Dict[str, object]) -> None:
    ensure_parent(path)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
