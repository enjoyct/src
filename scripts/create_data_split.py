from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

TARGET_COLUMNS = ["cod_mg_L", "no3_mg_L", "turbidity_ntu"]
LABEL_COLUMNS = ["sample_prefix", "cod_code", "no3_code", "turbidity_code"]
SPLIT_NAMES = ["train", "val", "test"]


def load_metadata(metadata_csv: Path) -> pd.DataFrame:
    metadata = pd.read_csv(metadata_csv)
    if "label_complete" in metadata.columns:
        metadata = metadata.loc[metadata["label_complete"] == True].copy()
    required = {"sample_name", *LABEL_COLUMNS, *TARGET_COLUMNS}
    missing = required.difference(metadata.columns)
    if missing:
        raise ValueError(f"Missing required columns in metadata.csv: {sorted(missing)}")
    metadata = metadata.drop_duplicates(subset=["sample_name"]).reset_index(drop=True)
    return metadata


def ratio_map(train_ratio: float, val_ratio: float) -> Dict[str, float]:
    return {
        "train": float(train_ratio),
        "val": float(val_ratio),
        "test": float(1.0 - train_ratio - val_ratio),
    }


def allocate_counts(total: int, ratios: Dict[str, float]) -> Dict[str, int]:
    raw = {split: total * ratios[split] for split in SPLIT_NAMES}
    counts = {split: int(np.floor(raw[split])) for split in SPLIT_NAMES}
    remaining = total - sum(counts.values())
    order = sorted(
        SPLIT_NAMES,
        key=lambda split: (raw[split] - counts[split], ratios[split]),
        reverse=True,
    )
    for split in order[:remaining]:
        counts[split] += 1
    return counts


def build_sample_labels(metadata: pd.DataFrame) -> Tuple[List[List[str]], Counter[str]]:
    sample_labels: List[List[str]] = []
    label_totals: Counter[str] = Counter()

    for row in metadata.itertuples(index=False):
        labels = [f"{column}={getattr(row, column)}" for column in LABEL_COLUMNS]
        sample_labels.append(labels)
        label_totals.update(labels)

    return sample_labels, label_totals


def choose_split_for_sample(
    labels: List[str],
    desired_label_counts: Dict[str, Dict[str, int]],
    remaining_capacity: Dict[str, int],
    target_split_sizes: Dict[str, int],
    rng: np.random.Generator,
    focus_label: str | None = None,
) -> str:
    eligible = [split for split in SPLIT_NAMES if remaining_capacity[split] > 0]
    if not eligible:
        raise RuntimeError("No eligible split remains while samples are still unassigned.")

    scored_splits = []
    for split in eligible:
        focus_need = desired_label_counts[split].get(focus_label, 0) if focus_label is not None else 0
        positive_need_sum = sum(max(desired_label_counts[split].get(label, 0), 0) for label in labels)
        positive_need_count = sum(1 for label in labels if desired_label_counts[split].get(label, 0) > 0)
        raw_need_sum = sum(desired_label_counts[split].get(label, 0) for label in labels)
        remaining_ratio = remaining_capacity[split] / max(1, target_split_sizes[split])
        scored_splits.append(
            (
                max(focus_need, 0),
                focus_need,
                positive_need_sum,
                positive_need_count,
                raw_need_sum,
                remaining_ratio,
                rng.random(),
                split,
            )
        )
    return max(scored_splits)[-1]


def create_split_candidate(metadata: pd.DataFrame, train_ratio: float, val_ratio: float, seed: int) -> pd.DataFrame:
    ratios = ratio_map(train_ratio, val_ratio)
    rng = np.random.default_rng(seed)

    sample_labels, label_totals = build_sample_labels(metadata)
    target_split_sizes = allocate_counts(len(metadata), ratios)
    remaining_capacity = target_split_sizes.copy()

    desired_label_counts: Dict[str, Dict[str, int]] = {split: {} for split in SPLIT_NAMES}
    for label, total in label_totals.items():
        allocation = allocate_counts(total, ratios)
        for split in SPLIT_NAMES:
            desired_label_counts[split][label] = allocation[split]

    label_to_indices: Dict[str, set[int]] = {label: set() for label in label_totals}
    for idx, labels in enumerate(sample_labels):
        for label in labels:
            label_to_indices[label].add(idx)

    remaining_label_supply = Counter(label_totals)
    unassigned = set(range(len(metadata)))
    split_labels = np.empty(len(metadata), dtype=object)

    while unassigned:
        active_labels = [
            (len(label_to_indices[label] & unassigned), label)
            for label in label_totals
            if len(label_to_indices[label] & unassigned) > 0
        ]
        if not active_labels:
            break

        _, selected_label = min(active_labels, key=lambda item: (item[0], rng.random()))
        candidates = list(label_to_indices[selected_label] & unassigned)

        scored_candidates = []
        for idx in candidates:
            scarcity = sum(1.0 / max(1, remaining_label_supply[label]) for label in sample_labels[idx])
            scored_candidates.append((scarcity, rng.random(), idx))
        sample_idx = max(scored_candidates)[-1]

        split = choose_split_for_sample(
            labels=sample_labels[sample_idx],
            desired_label_counts=desired_label_counts,
            remaining_capacity=remaining_capacity,
            target_split_sizes=target_split_sizes,
            rng=rng,
            focus_label=selected_label,
        )

        split_labels[sample_idx] = split
        remaining_capacity[split] -= 1
        for label in sample_labels[sample_idx]:
            desired_label_counts[split][label] -= 1
            remaining_label_supply[label] -= 1
        unassigned.remove(sample_idx)

    if unassigned:
        for sample_idx in list(unassigned):
            split = choose_split_for_sample(
                labels=sample_labels[sample_idx],
                desired_label_counts=desired_label_counts,
                remaining_capacity=remaining_capacity,
                target_split_sizes=target_split_sizes,
                rng=rng,
            )
            split_labels[sample_idx] = split
            remaining_capacity[split] -= 1
            unassigned.remove(sample_idx)

    split_df = metadata.copy()
    split_df["split"] = split_labels
    return split_df


def score_split_balance(split_df: pd.DataFrame, train_ratio: float, val_ratio: float) -> Tuple[int, float, int]:
    ratios = ratio_map(train_ratio, val_ratio)
    desired_split_sizes = allocate_counts(len(split_df), ratios)
    actual_split_sizes = split_df["split"].value_counts().reindex(SPLIT_NAMES, fill_value=0).astype(int).to_dict()
    size_error = int(sum(abs(actual_split_sizes[split] - desired_split_sizes[split]) for split in SPLIT_NAMES))

    missing_eval_levels = 0
    distribution_error = 0.0
    for column in LABEL_COLUMNS:
        table = (
            split_df.groupby(["split", column]).size().unstack(fill_value=0).reindex(index=SPLIT_NAMES, fill_value=0)
        )
        for split in ["val", "test"]:
            missing_eval_levels += sum(1 for level in table.columns if int(table.loc[split, level]) == 0)

        for level in table.columns:
            total = int(table[level].sum())
            expected = allocate_counts(total, ratios)
            for split in SPLIT_NAMES:
                distribution_error += abs(int(table.loc[split, level]) - expected[split])

    return missing_eval_levels, float(distribution_error), size_error


def list_missing_eval_levels(split_df: pd.DataFrame) -> List[Tuple[str, str, str]]:
    categorical_balance = summarize_categorical_balance(split_df)
    missing_items: List[Tuple[str, str, str]] = []
    for column in LABEL_COLUMNS:
        for split in ["val", "test"]:
            for level in categorical_balance[column]["missing_levels_by_split"][split]:
                missing_items.append((column, split, level))
    return missing_items


def refine_split_with_swaps(
    split_df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    max_rounds: int = 24,
) -> Tuple[pd.DataFrame, Tuple[int, float, int]]:
    current = split_df.copy()
    current_score = score_split_balance(current, train_ratio, val_ratio)

    for _ in range(max_rounds):
        missing_items = list_missing_eval_levels(current)
        if not missing_items:
            break

        best_candidate = None
        best_score = current_score
        for column, target_split, level in missing_items:
            donor_indices = current.index[
                (current["split"] != target_split) & (current[column].astype(str) == str(level))
            ]
            for donor_idx in donor_indices:
                donor_split = str(current.at[donor_idx, "split"])
                target_indices = current.index[current["split"] == target_split]
                for target_idx in target_indices:
                    candidate = current.copy()
                    candidate.at[donor_idx, "split"] = target_split
                    candidate.at[target_idx, "split"] = donor_split
                    candidate_score = score_split_balance(candidate, train_ratio, val_ratio)
                    if candidate_score < best_score:
                        best_candidate = candidate
                        best_score = candidate_score

        if best_candidate is None:
            break

        current = best_candidate
        current_score = best_score

    return current, current_score


def create_split_table(
    metadata: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    seed: int,
    search_iterations: int,
    refinement_pool_size: int = 6,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    if search_iterations < 1:
        raise ValueError("search_iterations must be at least 1.")
    if refinement_pool_size < 0:
        raise ValueError("refinement_pool_size must be non-negative.")

    candidate_pool: List[Tuple[Tuple[int, float, int], pd.DataFrame]] = []
    for offset in range(search_iterations):
        candidate_seed = seed + offset * 9973
        candidate = create_split_candidate(metadata, train_ratio, val_ratio, candidate_seed)
        raw_score = score_split_balance(candidate, train_ratio, val_ratio)
        candidate_pool.append((raw_score, candidate))

    candidate_pool.sort(key=lambda item: item[0])
    if refinement_pool_size == 0:
        best_score, best_split = candidate_pool[0]
    else:
        best_split = None
        best_score = None
        for raw_score, candidate in candidate_pool[: min(refinement_pool_size, len(candidate_pool))]:
            refined_candidate, refined_score = refine_split_with_swaps(candidate, train_ratio, val_ratio)
            score = refined_score if refined_score < raw_score else raw_score
            final_candidate = refined_candidate if refined_score < raw_score else candidate
            if best_score is None or score < best_score:
                best_split = final_candidate
                best_score = score

    if best_split is None or best_score is None:
        raise RuntimeError("Failed to create a valid split candidate.")

    diagnostics = {
        "search_iterations": int(search_iterations),
        "refinement_pool_size": int(refinement_pool_size),
        "selected_seed": int(seed),
        "selected_score": {
            "missing_eval_levels": int(best_score[0]),
            "distribution_error": float(best_score[1]),
            "size_error": int(best_score[2]),
        },
    }
    return best_split, diagnostics


def summarize_targets(split_df: pd.DataFrame) -> Dict[str, Dict[str, Dict[str, float]]]:
    target_summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for split_name, group in split_df.groupby("split"):
        stats: Dict[str, Dict[str, float]] = {}
        for col in TARGET_COLUMNS:
            stats[col] = {
                "min": float(group[col].min()),
                "max": float(group[col].max()),
                "mean": float(group[col].mean()),
                "std": float(group[col].std(ddof=0)),
            }
        target_summary[split_name] = stats
    return target_summary


def summarize_categorical_balance(split_df: pd.DataFrame) -> Dict[str, Dict[str, object]]:
    summary: Dict[str, Dict[str, object]] = {}
    for column in LABEL_COLUMNS:
        table = (
            split_df.groupby(["split", column]).size().unstack(fill_value=0).reindex(index=SPLIT_NAMES, fill_value=0)
        )
        summary[column] = {
            "counts_by_split": {
                split: {str(level): int(table.loc[split, level]) for level in table.columns}
                for split in SPLIT_NAMES
            },
            "missing_levels_by_split": {
                split: [str(level) for level in table.columns if int(table.loc[split, level]) == 0]
                for split in SPLIT_NAMES
            },
        }
    return summary


def summarize_split(
    split_df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    seed: int,
    diagnostics: Dict[str, object],
) -> Dict[str, object]:
    ratios = ratio_map(train_ratio, val_ratio)
    split_counts = (
        split_df["split"].value_counts().reindex(SPLIT_NAMES, fill_value=0).astype(int).to_dict()
    )
    return {
        "strategy": "multilabel_iterative_balance_v1",
        "seed": seed,
        "ratios": ratios,
        "split_counts": split_counts,
        **diagnostics,
        "target_summary": summarize_targets(split_df),
        "categorical_balance": summarize_categorical_balance(split_df),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a reproducible train/val/test split using balanced categorical label coverage."
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "processed" / "metadata.csv",
        help="Metadata file created by preprocessing.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "processed" / "splits",
        help="Directory used to save the split table and summary.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Train split ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--search-iterations",
        type=int,
        default=64,
        help="How many stochastic candidate splits to evaluate before selecting the best one.",
    )
    parser.add_argument(
        "--refinement-pool-size",
        type=int,
        default=0,
        help="How many of the best coarse candidates to refine using local sample swaps. Use 0 to skip refinement.",
    )
    args = parser.parse_args()

    if args.train_ratio <= 0 or args.val_ratio <= 0 or args.train_ratio + args.val_ratio >= 1:
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1.")

    metadata = load_metadata(args.metadata_csv.resolve())
    split_df, diagnostics = create_split_table(
        metadata,
        args.train_ratio,
        args.val_ratio,
        args.seed,
        args.search_iterations,
        args.refinement_pool_size,
    )
    summary = summarize_split(split_df, args.train_ratio, args.val_ratio, args.seed, diagnostics)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    split_path = output_dir / f"split_seed{args.seed}.csv"
    summary_path = output_dir / f"split_seed{args.seed}_summary.json"

    split_df.to_csv(split_path, index=False, encoding="utf-8-sig")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Split generation complete.")
    print(f"Saved split table to: {split_path}")
    print(f"Saved summary to: {summary_path}")
    print(f"Split counts: {summary['split_counts']}")
    print(f"Search iterations: {summary['search_iterations']}")
    print(f"Selected score: {summary['selected_score']}")
    for column in LABEL_COLUMNS:
        missing = summary["categorical_balance"][column]["missing_levels_by_split"]
        print(f"{column} coverage gaps: {missing}")


if __name__ == "__main__":
    main()
