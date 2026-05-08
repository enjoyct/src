from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import make_scorer, mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from model_common import TARGET_COLUMNS, compute_metrics, load_base_dataset, save_json, save_predictions, split_indices


def negative_rmse(y_true, y_pred):
    return -float(np.sqrt(mean_squared_error(y_true, y_pred)))


NEG_RMSE = make_scorer(negative_rmse, greater_is_better=True)


def fit_plsr(X_train: np.ndarray, y_train: np.ndarray, cv_folds: int, n_jobs: int) -> GridSearchCV:
    max_components = min(20, X_train.shape[0] - 1, X_train.shape[1], y_train.shape[1] + 10)
    component_grid = list(range(2, max_components + 1))
    if 1 not in component_grid:
        component_grid = [1] + component_grid

    pipeline = Pipeline(
        steps=[
            ("x_scaler", StandardScaler()),
            ("plsr", PLSRegression(scale=False, max_iter=1000)),
        ]
    )
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid={"plsr__n_components": component_grid},
        scoring=NEG_RMSE,
        cv=cv,
        n_jobs=n_jobs,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search


def fit_svr(X_train: np.ndarray, y_train: np.ndarray, cv_folds: int, n_jobs: int) -> GridSearchCV:
    base_estimator = MultiOutputRegressor(SVR(kernel="rbf"))
    model = TransformedTargetRegressor(
        regressor=Pipeline(
            steps=[
                ("x_scaler", StandardScaler()),
                ("svr", base_estimator),
            ]
        ),
        transformer=StandardScaler(),
        check_inverse=False,
    )
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
    param_grid = {
        "regressor__svr__estimator__C": [1.0, 5.0, 10.0, 20.0],
        "regressor__svr__estimator__epsilon": [0.01, 0.05, 0.1],
        "regressor__svr__estimator__gamma": ["scale", 0.01, 0.05, 0.1],
    }
    search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring=NEG_RMSE,
        cv=cv,
        n_jobs=n_jobs,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search


def evaluate_model(name: str, estimator, dataset: Dict[str, object], output_dir: Path, extra_summary: Dict[str, object]) -> Dict[str, object]:
    X = dataset["X"]
    y = dataset["y"]
    sample_names = dataset["sample_names"]
    splits = dataset["splits"]
    split_map = split_indices(splits)
    y_pred = estimator.predict(X)

    metrics = {
        split_name: compute_metrics(y[indices], y_pred[indices])
        for split_name, indices in split_map.items()
    }
    summary = {
        "model_name": name,
        "target_columns": TARGET_COLUMNS,
        "metrics": metrics,
        **extra_summary,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / f"{name}_summary.json", summary)
    save_predictions(output_dir / f"{name}_predictions.csv", sample_names, splits, y, y_pred)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate PLSR and SVR baselines for water-quality prediction.")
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
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "traditional",
        help="Directory used to save metrics and predictions.",
    )
    parser.add_argument("--cv-folds", type=int, default=5, help="Cross-validation folds used for hyperparameter search on the training split.")
    parser.add_argument("--n-jobs", type=int, default=1, help="Parallel jobs for GridSearchCV. Use 1 in restricted Windows environments.")
    args = parser.parse_args()

    dataset = load_base_dataset(args.data_npz.resolve(), args.split_csv.resolve())
    split_map = split_indices(dataset["splits"])
    X_train = dataset["X"][split_map["train"]]
    y_train = dataset["y"][split_map["train"]]

    plsr_search = fit_plsr(X_train, y_train, args.cv_folds, args.n_jobs)
    plsr_summary = evaluate_model(
        name="plsr",
        estimator=plsr_search.best_estimator_,
        dataset=dataset,
        output_dir=args.output_dir.resolve(),
        extra_summary={
            "best_params": plsr_search.best_params_,
            "best_cv_score_neg_rmse": float(plsr_search.best_score_),
        },
    )

    svr_search = fit_svr(X_train, y_train, args.cv_folds, args.n_jobs)
    svr_summary = evaluate_model(
        name="svr",
        estimator=svr_search.best_estimator_,
        dataset=dataset,
        output_dir=args.output_dir.resolve(),
        extra_summary={
            "best_params": svr_search.best_params_,
            "best_cv_score_neg_rmse": float(svr_search.best_score_),
        },
    )

    leaderboard = pd.DataFrame(
        [
            {
                "model": "plsr",
                "val_rmse_mean": plsr_summary["metrics"]["val"]["aggregate"]["rmse_mean"],
                "test_rmse_mean": plsr_summary["metrics"]["test"]["aggregate"]["rmse_mean"],
                "test_r2_mean": plsr_summary["metrics"]["test"]["aggregate"]["r2_mean"],
            },
            {
                "model": "svr",
                "val_rmse_mean": svr_summary["metrics"]["val"]["aggregate"]["rmse_mean"],
                "test_rmse_mean": svr_summary["metrics"]["test"]["aggregate"]["rmse_mean"],
                "test_r2_mean": svr_summary["metrics"]["test"]["aggregate"]["r2_mean"],
            },
        ]
    ).sort_values(by=["val_rmse_mean", "test_rmse_mean"]).reset_index(drop=True)
    leaderboard.to_csv(args.output_dir.resolve() / "traditional_leaderboard.csv", index=False, encoding="utf-8-sig")

    print("Traditional model training complete.")
    print(leaderboard.to_string(index=False))


if __name__ == "__main__":
    main()




