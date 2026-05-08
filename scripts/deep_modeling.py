from __future__ import annotations

import copy
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from .model_common import TARGET_COLUMNS, compute_metrics, load_base_dataset, save_json, save_predictions, split_indices
except ImportError:
    from model_common import TARGET_COLUMNS, compute_metrics, load_base_dataset, save_json, save_predictions, split_indices


class SpectralDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.MaxPool1d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CNN1DRegressor(nn.Module):
    def __init__(
        self,
        input_length: int,
        conv_channels: Tuple[int, int, int],
        kernel_sizes: Tuple[int, int, int],
        hidden_dim: int,
        input_dropout: float,
        head_dropout: float,
        output_dim: int = 3,
    ) -> None:
        super().__init__()
        blocks: List[nn.Module] = []
        in_channels = 1
        for out_channels, kernel_size in zip(conv_channels, kernel_sizes):
            blocks.append(ConvBlock(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size))
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, input_length)
            feat = self.features(dummy)
            flattened_dim = feat.shape[1] * feat.shape[2]

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(input_dropout),
            nn.Linear(flattened_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class AttentionBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float, mlp_ratio: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_input = self.norm1(x)
        attn_out, _ = self.attn(attn_input, attn_input, attn_input)
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class CNN1DAttentionRegressor(nn.Module):
    def __init__(
        self,
        stem_channels: Tuple[int, int, int],
        kernel_sizes: Tuple[int, int, int],
        attention_heads: int,
        attention_dropout: float,
        mlp_ratio: float,
        head_hidden_dim: int,
        input_dropout: float,
        head_dropout: float,
        output_dim: int = 3,
    ) -> None:
        super().__init__()
        blocks: List[nn.Module] = []
        in_channels = 1
        for out_channels, kernel_size in zip(stem_channels, kernel_sizes):
            blocks.append(ConvBlock(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size))
            in_channels = out_channels
        self.stem = nn.Sequential(*blocks)
        embed_dim = stem_channels[-1]
        self.sequence_dropout = nn.Dropout(input_dropout)
        self.attention = AttentionBlock(
            embed_dim=embed_dim,
            num_heads=attention_heads,
            dropout=attention_dropout,
            mlp_ratio=mlp_ratio,
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(head_dropout),
            nn.Linear(embed_dim, head_hidden_dim),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(head_hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = x.transpose(1, 2)
        x = self.sequence_dropout(x)
        x = self.attention(x)
        x = x.transpose(1, 2)
        x = self.pool(x)
        return self.head(x)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)


def standardize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean) / std).astype(np.float32)


def load_augmented_training_data(augmented_npz: Path, train_source_names: np.ndarray) -> Dict[str, np.ndarray]:
    data = np.load(augmented_npz, allow_pickle=True)
    source_names = np.array([str(name) for name in data["source_sample_names"]], dtype=object)
    mask = np.isin(source_names, train_source_names)
    X = data["X"][mask].astype(np.float32)
    y = np.stack([data["cod"][mask], data["no3"][mask], data["turbidity"][mask]], axis=1).astype(np.float32)
    sample_names = np.array([str(name) for name in data["sample_names"][mask]], dtype=object)
    return {"X": X, "y": y, "sample_names": sample_names}


def default_model_configs() -> Dict[str, Dict[str, object]]:
    return {
        "cnn1d": {
            "conv_channels": (32, 64, 128),
            "kernel_sizes": (9, 7, 5),
            "hidden_dim": 256,
            "input_dropout": 0.25,
            "head_dropout": 0.20,
        },
        "cnn1d_attention": {
            "stem_channels": (32, 64, 96),
            "kernel_sizes": (9, 7, 5),
            "attention_heads": 4,
            "attention_dropout": 0.15,
            "mlp_ratio": 2.0,
            "head_hidden_dim": 128,
            "input_dropout": 0.15,
            "head_dropout": 0.20,
        },
    }


def default_training_config(seed: int = 42) -> Dict[str, object]:
    return {
        "epochs": 120,
        "batch_size": 32,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "patience": 20,
        "seed": seed,
        "grad_clip_norm": None,
    }


def prepare_deep_learning_data(
    data_npz: Path,
    split_csv: Path,
    augmented_npz: Optional[Path],
    use_augmentation: bool,
) -> Dict[str, object]:
    dataset = load_base_dataset(data_npz.resolve(), split_csv.resolve())
    split_map = split_indices(dataset["splits"])
    X = dataset["X"]
    y = dataset["y"]
    sample_names = dataset["sample_names"]

    X_train_orig = X[split_map["train"]]
    y_train_orig = y[split_map["train"]]
    train_names_orig = sample_names[split_map["train"]]

    x_mean = X_train_orig.mean(axis=0, keepdims=True)
    x_std = X_train_orig.std(axis=0, keepdims=True)
    x_std[x_std < 1e-6] = 1.0

    y_mean = y_train_orig.mean(axis=0, keepdims=True)
    y_std = y_train_orig.std(axis=0, keepdims=True)
    y_std[y_std < 1e-6] = 1.0

    if use_augmentation:
        if augmented_npz is None:
            raise ValueError("Augmented training data was requested but no augmented npz path was provided.")
        augmented = load_augmented_training_data(augmented_npz.resolve(), train_names_orig)
        X_train = augmented["X"]
        y_train = augmented["y"]
        train_names = augmented["sample_names"]
    else:
        X_train = X_train_orig
        y_train = y_train_orig
        train_names = train_names_orig

    train = {
        "X": standardize(X_train, x_mean, x_std),
        "y": ((y_train - y_mean) / y_std).astype(np.float32),
        "sample_names": np.array(train_names, dtype=object),
    }

    eval_splits: Dict[str, Dict[str, np.ndarray]] = {}
    for split_name in ["train", "val", "test"]:
        indices = split_map[split_name]
        eval_splits[split_name] = {
            "X": standardize(X[indices], x_mean, x_std),
            "y": ((y[indices] - y_mean) / y_std).astype(np.float32),
            "sample_names": np.array(sample_names[indices], dtype=object),
            "split_names": np.array([split_name] * len(indices), dtype=object),
        }

    return {
        "input_length": int(X.shape[1]),
        "train": train,
        "eval_splits": eval_splits,
        "stats": {"y_mean": y_mean.astype(np.float32), "y_std": y_std.astype(np.float32)},
        "used_augmentation": bool(use_augmentation),
        "train_original_count": int(len(split_map["train"])),
        "train_optimization_count": int(len(train["X"])),
        "val_count": int(len(split_map["val"])),
        "test_count": int(len(split_map["test"])),
    }


def create_data_loaders(
    data_bundle: Dict[str, object],
    batch_size: int,
) -> Tuple[DataLoader, Dict[str, DataLoader], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    train = data_bundle["train"]
    eval_splits = data_bundle["eval_splits"]

    train_loader = DataLoader(
        SpectralDataset(train["X"][:, None, :], train["y"]),
        batch_size=batch_size,
        shuffle=True,
    )

    eval_loaders: Dict[str, DataLoader] = {}
    sample_name_map: Dict[str, np.ndarray] = {}
    split_name_map: Dict[str, np.ndarray] = {}
    for split_name, split_data in eval_splits.items():
        eval_loaders[split_name] = DataLoader(
            SpectralDataset(split_data["X"][:, None, :], split_data["y"]),
            batch_size=batch_size,
            shuffle=False,
        )
        sample_name_map[split_name] = split_data["sample_names"]
        split_name_map[split_name] = split_data["split_names"]

    return train_loader, eval_loaders, sample_name_map, split_name_map


def build_model(model_type: str, input_length: int, model_config: Dict[str, object]) -> nn.Module:
    if model_type == "cnn1d":
        return CNN1DRegressor(
            input_length=input_length,
            conv_channels=tuple(model_config["conv_channels"]),
            kernel_sizes=tuple(model_config["kernel_sizes"]),
            hidden_dim=int(model_config["hidden_dim"]),
            input_dropout=float(model_config["input_dropout"]),
            head_dropout=float(model_config["head_dropout"]),
        )
    if model_type == "cnn1d_attention":
        return CNN1DAttentionRegressor(
            stem_channels=tuple(model_config["stem_channels"]),
            kernel_sizes=tuple(model_config["kernel_sizes"]),
            attention_heads=int(model_config["attention_heads"]),
            attention_dropout=float(model_config["attention_dropout"]),
            mlp_ratio=float(model_config["mlp_ratio"]),
            head_hidden_dim=int(model_config["head_hidden_dim"]),
            input_dropout=float(model_config["input_dropout"]),
            head_dropout=float(model_config["head_dropout"]),
        )
    raise ValueError(f"Unsupported model type: {model_type}")


def build_loss(training_config: Dict[str, object]) -> nn.Module:
    loss_name = str(training_config.get("loss_name", "mse")).lower()

    raw_target_weights = training_config.get("target_weights")
    target_weights = None
    if raw_target_weights is not None:
        target_weights = np.asarray(raw_target_weights, dtype=np.float32)
        if target_weights.shape != (len(TARGET_COLUMNS),):
            raise ValueError(
                f"target_weights must contain exactly {len(TARGET_COLUMNS)} values, "
                f"got shape {target_weights.shape}."
            )
        if np.any(target_weights <= 0):
            raise ValueError("target_weights must all be positive.")
        target_weights = target_weights / float(np.mean(target_weights))

    if target_weights is None:
        if loss_name == "mse":
            return nn.MSELoss()
        if loss_name == "smooth_l1":
            beta = float(training_config.get("loss_beta", 1.0))
            return nn.SmoothL1Loss(beta=beta)
        if loss_name == "l1":
            return nn.L1Loss()

    weights_tensor = torch.tensor(target_weights, dtype=torch.float32)

    class WeightedMultiTargetLoss(nn.Module):
        def __init__(self, name: str, weights: torch.Tensor, beta: float = 1.0) -> None:
            super().__init__()
            self.name = name
            self.beta = beta
            self.register_buffer("weights", weights.view(1, -1))

        def forward(self, outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            if self.name == "mse":
                per_target_loss = (outputs - targets) ** 2
            elif self.name == "smooth_l1":
                per_target_loss = F.smooth_l1_loss(outputs, targets, beta=self.beta, reduction="none")
            elif self.name == "l1":
                per_target_loss = torch.abs(outputs - targets)
            else:
                raise ValueError(f"Unsupported weighted loss_name: {self.name}")
            return (per_target_loss * self.weights).mean()

    if loss_name == "mse":
        return WeightedMultiTargetLoss(name="mse", weights=weights_tensor)
    if loss_name == "smooth_l1":
        beta = float(training_config.get("loss_beta", 1.0))
        return WeightedMultiTargetLoss(name="smooth_l1", weights=weights_tensor, beta=beta)
    if loss_name == "l1":
        return WeightedMultiTargetLoss(name="l1", weights=weights_tensor)
    raise ValueError(f"Unsupported loss_name: {loss_name}")


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    y_mean: np.ndarray,
    y_std: np.ndarray,
) -> Dict[str, np.ndarray]:
    model.eval()
    preds: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            outputs = model(batch_x).cpu().numpy()
            preds.append(outputs)
            targets.append(batch_y.cpu().numpy())
    pred_norm = np.vstack(preds)
    true_norm = np.vstack(targets)
    y_pred = pred_norm * y_std + y_mean
    y_true = true_norm * y_std + y_mean
    return {"y_true": y_true, "y_pred": y_pred}


def train_single_model(
    model_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    eval_loaders: Dict[str, DataLoader],
    sample_name_map: Dict[str, np.ndarray],
    split_name_map: Dict[str, np.ndarray],
    device: torch.device,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    training_config: Dict[str, object],
    model_config: Dict[str, object],
    output_dir: Optional[Path],
    artifact_mode: str,
    extra_summary: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    criterion = build_loss(training_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_config["lr"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=max(3, int(training_config["patience"]) // 3),
    )

    best_val = float("inf")
    best_state = None
    best_epoch = 0
    no_improve = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, int(training_config["epochs"]) + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()

            grad_clip_norm = training_config.get("grad_clip_norm")
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_norm))

            optimizer.step()
            total_loss += float(loss.item()) * batch_x.size(0)
            total_count += batch_x.size(0)

        train_loss = total_loss / max(1, total_count)
        val_eval = evaluate_model(model, eval_loaders["val"], device, y_mean, y_std)
        val_metrics = compute_metrics(val_eval["y_true"], val_eval["y_pred"])
        val_rmse = val_metrics["aggregate"]["rmse_mean"]
        scheduler.step(val_rmse)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_rmse_mean": val_rmse,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )

        if val_rmse < best_val:
            best_val = val_rmse
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= int(training_config["patience"]):
                break

    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)

    metrics: Dict[str, object] = {}
    prediction_frames: List[pd.DataFrame] = []
    for split_name, loader in eval_loaders.items():
        evaluation = evaluate_model(model, loader, device, y_mean, y_std)
        metrics[split_name] = compute_metrics(evaluation["y_true"], evaluation["y_pred"])
        prediction_frames.append(
            pd.DataFrame(
                {
                    "sample_name": sample_name_map[split_name],
                    "split": split_name_map[split_name],
                    "cod_true": evaluation["y_true"][:, 0],
                    "cod_pred": evaluation["y_pred"][:, 0],
                    "no3_true": evaluation["y_true"][:, 1],
                    "no3_pred": evaluation["y_pred"][:, 1],
                    "turbidity_true": evaluation["y_true"][:, 2],
                    "turbidity_pred": evaluation["y_pred"][:, 2],
                }
            )
        )

        if output_dir is not None and artifact_mode == "full":
            save_predictions(
                output_dir / f"{model_name}_{split_name}_predictions.csv",
                sample_name_map[split_name],
                split_name_map[split_name],
                evaluation["y_true"],
                evaluation["y_pred"],
            )

    summary = {
        "model_name": model_name,
        "target_columns": TARGET_COLUMNS,
        "model_config": json.loads(json.dumps(model_config, default=list)),
        "training_config": json.loads(json.dumps(training_config, default=list)),
        "best_epoch": best_epoch,
        "best_val_rmse_mean": best_val,
        "epochs_trained": len(history),
        "metrics": metrics,
    }
    if extra_summary:
        summary.update(extra_summary)

    if output_dir is not None and artifact_mode in {"summary", "full"}:
        output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).to_csv(output_dir / f"{model_name}_history.csv", index=False, encoding="utf-8-sig")
        save_json(output_dir / f"{model_name}_summary.json", summary)

        if artifact_mode == "full":
            torch.save(best_state, output_dir / f"{model_name}_best.pt")
            pd.concat(prediction_frames, axis=0, ignore_index=True).to_csv(
                output_dir / f"{model_name}_predictions.csv",
                index=False,
                encoding="utf-8-sig",
            )

    return summary


def run_deep_experiment(
    model_type: str,
    model_config: Dict[str, object],
    training_config: Dict[str, object],
    data_bundle: Dict[str, object],
    output_dir: Optional[Path],
    artifact_mode: str = "full",
    extra_summary: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    set_seed(int(training_config["seed"]))
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    train_loader, eval_loaders, sample_name_map, split_name_map = create_data_loaders(
        data_bundle=data_bundle,
        batch_size=int(training_config["batch_size"]),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_type=model_type, input_length=int(data_bundle["input_length"]), model_config=model_config).to(device)

    stats = data_bundle["stats"]
    merged_summary = {
        "device": str(device),
        "used_augmentation": bool(data_bundle["used_augmentation"]),
        "train_original_count": int(data_bundle["train_original_count"]),
        "train_optimization_count": int(data_bundle["train_optimization_count"]),
        "val_count": int(data_bundle["val_count"]),
        "test_count": int(data_bundle["test_count"]),
    }
    if extra_summary:
        merged_summary.update(extra_summary)

    return train_single_model(
        model_name=model_type,
        model=model,
        train_loader=train_loader,
        eval_loaders=eval_loaders,
        sample_name_map=sample_name_map,
        split_name_map=split_name_map,
        device=device,
        y_mean=stats["y_mean"],
        y_std=stats["y_std"],
        training_config=training_config,
        model_config=model_config,
        output_dir=output_dir,
        artifact_mode=artifact_mode,
        extra_summary=merged_summary,
    )
