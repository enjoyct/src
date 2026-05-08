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


TARGETS = ["COD", "NO3", "Turbidity"]
CODE_COLUMNS = ["cod_code", "no3_code", "turbidity_code"]
VALUE_COLUMNS = ["cod_mg_L", "no3_mg_L", "turbidity_ntu"]
SPLIT_NAMES = ["train", "val", "test"]


def natural_code_key(code: str) -> Tuple[str, int]:
    return code[0], int(code[1:])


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


def save_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_label_schema(label_mapping_csv: Path) -> Dict[str, object]:
    mapping = pd.read_csv(label_mapping_csv)
    mapping["code"] = mapping["code"].astype(str)
    mapping["parameter"] = mapping["parameter"].astype(str)
    mapping["value"] = pd.to_numeric(mapping["value"], errors="raise").astype(float)

    target_specs = {
        "COD": ("A", "cod_code", "cod_mg_L"),
        "NO3": ("B", "no3_code", "no3_mg_L"),
        "Turbidity": ("D", "turbidity_code", "turbidity_ntu"),
    }
    schema: Dict[str, object] = {"targets": TARGETS, "target_specs": target_specs}
    class_codes: Dict[str, List[str]] = {}
    class_values: Dict[str, List[float]] = {}
    code_to_index: Dict[str, Dict[str, int]] = {}
    code_to_value: Dict[str, float] = {}

    for target, (prefix, _, _) in target_specs.items():
        sub = mapping[mapping["code"].str.startswith(prefix)].copy()
        sub = sub.sort_values("code", key=lambda series: series.map(lambda code: natural_code_key(str(code))[1]))
        codes = sub["code"].astype(str).tolist()
        values = sub["value"].astype(float).tolist()
        class_codes[target] = codes
        class_values[target] = values
        code_to_index[target] = {code: idx for idx, code in enumerate(codes)}
        code_to_value.update(dict(zip(codes, values)))

    schema["class_codes"] = class_codes
    schema["class_values"] = class_values
    schema["code_to_index"] = code_to_index
    schema["code_to_value"] = code_to_value
    schema["num_classes"] = {target: len(class_codes[target]) for target in TARGETS}
    return schema


class SpectralClassificationDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X[:, None, :], dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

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


class CNN1DMultiTaskClassifier(nn.Module):
    def __init__(
        self,
        input_length: int,
        conv_channels: Tuple[int, int, int],
        kernel_sizes: Tuple[int, int, int],
        hidden_dim: int,
        input_dropout: float,
        head_dropout: float,
        num_classes: Tuple[int, int, int],
    ) -> None:
        super().__init__()
        blocks: List[nn.Module] = []
        in_channels = 1
        for out_channels, kernel_size in zip(conv_channels, kernel_sizes):
            blocks.append(ConvBlock(in_channels, out_channels, kernel_size))
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)
        with torch.no_grad():
            dummy = torch.zeros(1, 1, input_length)
            feat = self.features(dummy)
            flattened_dim = feat.shape[1] * feat.shape[2]

        self.trunk = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(input_dropout),
            nn.Linear(flattened_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(head_dropout),
        )
        self.cod_head = nn.Linear(hidden_dim, num_classes[0])
        self.no3_head = nn.Linear(hidden_dim, num_classes[1])
        self.turbidity_head = nn.Linear(hidden_dim, num_classes[2])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.trunk(self.features(x))
        return self.cod_head(z), self.no3_head(z), self.turbidity_head(z)


def encode_labels(frame: pd.DataFrame, schema: Dict[str, object]) -> np.ndarray:
    code_to_index = schema["code_to_index"]
    columns = ["cod_code", "no3_code", "turbidity_code"]
    targets = ["COD", "NO3", "Turbidity"]
    encoded = []
    for target, column in zip(targets, columns):
        mapper = code_to_index[target]
        encoded.append(frame[column].astype(str).map(mapper).to_numpy(dtype=np.int64))
    return np.stack(encoded, axis=1)


def standardize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean) / std).astype(np.float32)


def load_augmented_training_data(
    augmented_npz: Path,
    train_source_names: np.ndarray,
    train_label_map: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    data = np.load(augmented_npz, allow_pickle=True)
    source_names = np.array([str(name) for name in data["source_sample_names"]], dtype=object)
    mask = np.isin(source_names, train_source_names)
    sample_names = np.array([str(name) for name in data["sample_names"][mask]], dtype=object)
    X = data["X"][mask].astype(np.float32)
    y = np.stack([train_label_map[str(name)] for name in source_names[mask]], axis=0).astype(np.int64)
    return {"X": X, "y": y, "sample_names": sample_names}


def prepare_classification_data(
    data_npz: Path,
    split_csv: Path,
    label_mapping_csv: Path,
    augmented_npz: Optional[Path],
    use_augmentation: bool,
) -> Dict[str, object]:
    schema = load_label_schema(label_mapping_csv)
    data = np.load(data_npz, allow_pickle=True)
    split_df = pd.read_csv(split_csv)

    all_names = [str(name) for name in data["sample_names"]]
    name_to_idx = {name: idx for idx, name in enumerate(all_names)}
    ordered_names = split_df["sample_name"].astype(str).tolist()
    indices = np.array([name_to_idx[name] for name in ordered_names], dtype=np.int64)
    X = data["X"][indices].astype(np.float32)
    y = encode_labels(split_df, schema)
    splits = split_df["split"].astype(str).to_numpy(dtype=object)

    train_indices = np.where(splits == "train")[0]
    X_train_orig = X[train_indices]
    y_train_orig = y[train_indices]
    train_names_orig = np.array(ordered_names, dtype=object)[train_indices]
    x_mean = X_train_orig.mean(axis=0, keepdims=True)
    x_std = X_train_orig.std(axis=0, keepdims=True)
    x_std[x_std < 1e-6] = 1.0

    if use_augmentation:
        if augmented_npz is None:
            raise ValueError("use_augmentation=True requires augmented_npz.")
        train_label_map = {str(name): y_train_orig[idx] for idx, name in enumerate(train_names_orig)}
        augmented = load_augmented_training_data(augmented_npz, train_names_orig, train_label_map)
        train_X = augmented["X"]
        train_y = augmented["y"]
        train_names = augmented["sample_names"]
    else:
        train_X = X_train_orig
        train_y = y_train_orig
        train_names = train_names_orig

    eval_splits: Dict[str, Dict[str, np.ndarray]] = {}
    sample_names = np.array(ordered_names, dtype=object)
    for split_name in SPLIT_NAMES:
        idx = np.where(splits == split_name)[0]
        eval_splits[split_name] = {
            "X": standardize(X[idx], x_mean, x_std),
            "y": y[idx].astype(np.int64),
            "sample_names": sample_names[idx],
            "split_names": np.array([split_name] * len(idx), dtype=object),
        }

    return {
        "input_length": int(X.shape[1]),
        "train": {
            "X": standardize(train_X, x_mean, x_std),
            "y": train_y.astype(np.int64),
            "sample_names": train_names,
        },
        "eval_splits": eval_splits,
        "x_mean": x_mean.astype(np.float32),
        "x_std": x_std.astype(np.float32),
        "schema": schema,
        "used_augmentation": bool(use_augmentation),
        "train_original_count": int(len(train_indices)),
        "train_optimization_count": int(len(train_X)),
        "val_count": int(len(eval_splits["val"]["X"])),
        "test_count": int(len(eval_splits["test"]["X"])),
    }


def create_loaders(data_bundle: Dict[str, object], batch_size: int) -> Tuple[DataLoader, Dict[str, DataLoader]]:
    train = data_bundle["train"]
    train_loader = DataLoader(
        SpectralClassificationDataset(train["X"], train["y"]),
        batch_size=batch_size,
        shuffle=True,
    )
    eval_loaders: Dict[str, DataLoader] = {}
    for split_name, split_data in data_bundle["eval_splits"].items():
        eval_loaders[split_name] = DataLoader(
            SpectralClassificationDataset(split_data["X"], split_data["y"]),
            batch_size=batch_size,
            shuffle=False,
        )
    return train_loader, eval_loaders


def class_weights_from_labels(labels: np.ndarray, num_classes: Tuple[int, int, int]) -> List[torch.Tensor]:
    weights = []
    for target_idx, n_classes in enumerate(num_classes):
        counts = np.bincount(labels[:, target_idx], minlength=n_classes).astype(np.float32)
        counts[counts == 0] = 1.0
        raw = counts.sum() / (n_classes * counts)
        weights.append(torch.tensor(raw / raw.mean(), dtype=torch.float32))
    return weights


def weighted_multitask_ce(
    logits: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    targets: torch.Tensor,
    target_weights: torch.Tensor,
    class_weights: Optional[List[torch.Tensor]] = None,
) -> torch.Tensor:
    losses = []
    for idx, output in enumerate(logits):
        weight = None if class_weights is None else class_weights[idx].to(output.device)
        losses.append(F.cross_entropy(output, targets[:, idx], weight=weight))
    stacked = torch.stack(losses)
    return (stacked * target_weights.to(stacked.device)).mean()


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    split_data: Dict[str, np.ndarray],
    schema: Dict[str, object],
) -> Dict[str, object]:
    model.eval()
    probs: List[List[np.ndarray]] = [[], [], []]
    pred_indices: List[List[np.ndarray]] = [[], [], []]
    targets: List[np.ndarray] = []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            logits = model(batch_x)
            for idx, output in enumerate(logits):
                prob = torch.softmax(output, dim=1).cpu().numpy()
                probs[idx].append(prob)
                pred_indices[idx].append(prob.argmax(axis=1))
            targets.append(batch_y.numpy())

    y_true = np.vstack(targets)
    y_pred = np.stack([np.concatenate(items) for items in pred_indices], axis=1)
    per_target = {}
    accuracies = []
    class_codes = schema["class_codes"]
    class_values = schema["class_values"]
    for idx, target in enumerate(TARGETS):
        correct = y_pred[:, idx] == y_true[:, idx]
        acc = float(correct.mean())
        accuracies.append(acc)
        per_target[target] = {"accuracy": acc, "correct": int(correct.sum()), "count": int(len(correct))}

    all_correct = np.all(y_pred == y_true, axis=1)
    metrics = {
        "per_target": per_target,
        "aggregate": {
            "mean_accuracy": float(np.mean(accuracies)),
            "all_target_accuracy": float(all_correct.mean()),
        },
    }

    rows = {
        "sample_name": split_data["sample_names"],
        "split": split_data["split_names"],
    }
    for idx, target in enumerate(TARGETS):
        codes = class_codes[target]
        values = class_values[target]
        target_key = "turbidity" if target == "Turbidity" else target.lower()
        rows[f"{target_key}_true_code"] = [codes[int(i)] for i in y_true[:, idx]]
        rows[f"{target_key}_pred_code"] = [codes[int(i)] for i in y_pred[:, idx]]
        rows[f"{target_key}_true_value"] = [values[int(i)] for i in y_true[:, idx]]
        rows[f"{target_key}_pred_value"] = [values[int(i)] for i in y_pred[:, idx]]
        rows[f"{target_key}_correct"] = y_pred[:, idx] == y_true[:, idx]
        rows[f"{target_key}_confidence"] = np.max(np.vstack(probs[idx]), axis=1)
    rows["all_correct"] = all_correct
    return {"metrics": metrics, "predictions": pd.DataFrame(rows)}


def build_classifier(input_length: int, model_config: Dict[str, object], schema: Dict[str, object]) -> nn.Module:
    num_classes_map = schema["num_classes"]
    return CNN1DMultiTaskClassifier(
        input_length=input_length,
        conv_channels=tuple(model_config["conv_channels"]),
        kernel_sizes=tuple(model_config["kernel_sizes"]),
        hidden_dim=int(model_config["hidden_dim"]),
        input_dropout=float(model_config["input_dropout"]),
        head_dropout=float(model_config["head_dropout"]),
        num_classes=(
            int(num_classes_map["COD"]),
            int(num_classes_map["NO3"]),
            int(num_classes_map["Turbidity"]),
        ),
    )


def run_classification_experiment(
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

    schema = data_bundle["schema"]
    train_loader, eval_loaders = create_loaders(data_bundle, int(training_config["batch_size"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_classifier(int(data_bundle["input_length"]), model_config, schema).to(device)

    raw_target_weights = np.asarray(training_config.get("target_weights", [1.0, 1.0, 1.0]), dtype=np.float32)
    target_weights = torch.tensor(raw_target_weights / raw_target_weights.mean(), dtype=torch.float32, device=device)
    num_classes = tuple(int(schema["num_classes"][target]) for target in TARGETS)
    class_weights = None
    if bool(training_config.get("use_class_weights", True)):
        class_weights = class_weights_from_labels(data_bundle["train"]["y"], num_classes)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_config["lr"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=max(3, int(training_config["patience"]) // 3),
    )

    best_val = -1.0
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
            logits = model(batch_x)
            loss = weighted_multitask_ce(logits, batch_y, target_weights, class_weights)
            loss.backward()
            grad_clip_norm = training_config.get("grad_clip_norm")
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_norm))
            optimizer.step()
            total_loss += float(loss.item()) * batch_x.size(0)
            total_count += batch_x.size(0)

        val_eval = evaluate_model(
            model,
            eval_loaders["val"],
            device,
            data_bundle["eval_splits"]["val"],
            schema,
        )
        val_accuracy = val_eval["metrics"]["aggregate"]["mean_accuracy"]
        scheduler.step(val_accuracy)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(1, total_count),
                "val_mean_accuracy": val_accuracy,
                "val_all_target_accuracy": val_eval["metrics"]["aggregate"]["all_target_accuracy"],
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        if val_accuracy > best_val:
            best_val = val_accuracy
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
    prediction_frames = []
    for split_name, loader in eval_loaders.items():
        evaluated = evaluate_model(
            model,
            loader,
            device,
            data_bundle["eval_splits"][split_name],
            schema,
        )
        metrics[split_name] = evaluated["metrics"]
        prediction_frames.append(evaluated["predictions"])
        if output_dir is not None and artifact_mode == "full":
            output_dir.mkdir(parents=True, exist_ok=True)
            evaluated["predictions"].to_csv(
                output_dir / f"cnn1d_classifier_{split_name}_predictions.csv",
                index=False,
                encoding="utf-8-sig",
            )

    summary = {
        "model_name": "cnn1d_classifier",
        "model_config": json.loads(json.dumps(model_config, default=list)),
        "training_config": json.loads(json.dumps(training_config, default=list)),
        "label_schema": {
            "targets": schema["targets"],
            "class_codes": schema["class_codes"],
            "class_values": schema["class_values"],
            "num_classes": schema["num_classes"],
        },
        "best_epoch": best_epoch,
        "best_val_mean_accuracy": best_val,
        "epochs_trained": len(history),
        "metrics": metrics,
        "used_augmentation": bool(data_bundle["used_augmentation"]),
        "train_original_count": int(data_bundle["train_original_count"]),
        "train_optimization_count": int(data_bundle["train_optimization_count"]),
        "val_count": int(data_bundle["val_count"]),
        "test_count": int(data_bundle["test_count"]),
        "device": str(device),
    }
    if extra_summary:
        summary.update(extra_summary)

    if output_dir is not None and artifact_mode in {"summary", "full"}:
        output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).to_csv(output_dir / "cnn1d_classifier_history.csv", index=False, encoding="utf-8-sig")
        save_json(output_dir / "cnn1d_classifier_summary.json", summary)
        if artifact_mode == "full":
            torch.save(best_state, output_dir / "cnn1d_classifier_best.pt")
            pd.concat(prediction_frames, axis=0, ignore_index=True).to_csv(
                output_dir / "cnn1d_classifier_predictions.csv",
                index=False,
                encoding="utf-8-sig",
            )
            np.savez_compressed(
                output_dir / "standardization_stats.npz",
                x_mean=data_bundle["x_mean"],
                x_std=data_bundle["x_std"],
            )
    return summary
