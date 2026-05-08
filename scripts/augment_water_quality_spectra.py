from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def load_subset(
    source_npz: Path,
    metadata_csv: Path,
    only_complete_labels: bool,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    data = np.load(source_npz, allow_pickle=True)
    metadata = pd.read_csv(metadata_csv)
    if "sample_name" not in metadata.columns:
        raise ValueError("metadata.csv must contain a 'sample_name' column.")

    if only_complete_labels:
        if "label_complete" not in metadata.columns:
            raise ValueError("metadata.csv must contain a 'label_complete' column.")
        metadata = metadata.loc[metadata["label_complete"] == True].copy()
    else:
        metadata = metadata.copy()

    all_sample_names = [str(name) for name in data["sample_names"]]
    name_to_index = {name: idx for idx, name in enumerate(all_sample_names)}
    missing = [name for name in metadata["sample_name"].astype(str) if name not in name_to_index]
    if missing:
        raise ValueError(f"Samples in metadata were not found in npz: {missing[:5]}")

    metadata = metadata.drop_duplicates(subset=["sample_name"]).reset_index(drop=True)
    indices = [name_to_index[name] for name in metadata["sample_name"].astype(str)]
    X = data["X"][indices].astype(np.float32)
    wavelengths = data["wavelengths"].astype(np.float32)
    return X, wavelengths, metadata


def apply_spectral_augmentation(
    spectrum: np.ndarray,
    wavelengths: np.ndarray,
    rng: np.random.Generator,
    amplitude_floor: float,
    scale_std: float,
    offset_ratio: float,
    slope_ratio: float,
    shift_max_nm: float,
    noise_ratio_range: Tuple[float, float],
) -> Tuple[np.ndarray, Dict[str, float]]:
    augmented = spectrum.astype(np.float32).copy()
    sample_scale = max(float(np.std(augmented)), amplitude_floor)
    normalized_axis = np.linspace(-1.0, 1.0, augmented.shape[0], dtype=np.float32)

    shift_nm = float(rng.uniform(-shift_max_nm, shift_max_nm))
    scale_factor = float(rng.normal(1.0, scale_std))
    offset = float(rng.normal(0.0, offset_ratio * sample_scale))
    slope = float(rng.normal(0.0, slope_ratio * sample_scale))
    noise_ratio = float(rng.uniform(noise_ratio_range[0], noise_ratio_range[1]))
    noise_std = float(noise_ratio * sample_scale)

    augmented = np.interp(
        wavelengths - shift_nm,
        wavelengths,
        augmented,
        left=float(augmented[0]),
        right=float(augmented[-1]),
    ).astype(np.float32)
    augmented = augmented * scale_factor
    augmented = augmented + offset + slope * normalized_axis
    augmented = augmented + rng.normal(0.0, noise_std, size=augmented.shape).astype(np.float32)

    params = {
        "shift_nm": shift_nm,
        "scale_factor": scale_factor,
        "offset": offset,
        "slope": slope,
        "noise_std": noise_std,
    }
    return augmented.astype(np.float32), params


def build_augmented_dataset(
    source_npz: Path,
    metadata_csv: Path,
    output_dir: Path,
    copies_per_sample: int,
    seed: int,
    only_complete_labels: bool,
    scale_std: float,
    offset_ratio: float,
    slope_ratio: float,
    shift_max_nm: float,
    noise_min_ratio: float,
    noise_max_ratio: float,
) -> Dict[str, object]:
    X, wavelengths, metadata = load_subset(
        source_npz=source_npz,
        metadata_csv=metadata_csv,
        only_complete_labels=only_complete_labels,
    )
    if copies_per_sample < 1:
        raise ValueError("copies_per_sample must be at least 1.")

    rng = np.random.default_rng(seed)
    amplitude_floor = max(float(np.median(np.std(X, axis=1))) * 0.1, 0.005)

    output_dir.mkdir(parents=True, exist_ok=True)

    augmented_rows: List[np.ndarray] = []
    augmented_metadata: List[Dict[str, object]] = []

    for row, spectrum in zip(metadata.itertuples(index=False), X):
        base_record = row._asdict()
        original_name = str(base_record["sample_name"])
        original_record = dict(base_record)
        original_record.update(
            {
                "source_sample_name": original_name,
                "augmented_sample_name": original_name,
                "augmentation_id": 0,
                "is_original": True,
                "shift_nm": 0.0,
                "scale_factor": 1.0,
                "offset": 0.0,
                "slope": 0.0,
                "noise_std": 0.0,
            }
        )
        augmented_rows.append(spectrum.astype(np.float32))
        augmented_metadata.append(original_record)

        sample_stem = Path(original_name).stem
        for aug_id in range(1, copies_per_sample + 1):
            augmented_spectrum, params = apply_spectral_augmentation(
                spectrum=spectrum,
                wavelengths=wavelengths,
                rng=rng,
                amplitude_floor=amplitude_floor,
                scale_std=scale_std,
                offset_ratio=offset_ratio,
                slope_ratio=slope_ratio,
                shift_max_nm=shift_max_nm,
                noise_ratio_range=(noise_min_ratio, noise_max_ratio),
            )
            augmented_name = f"{sample_stem}__aug{aug_id:02d}"
            new_record = dict(base_record)
            new_record.update(
                {
                    "source_sample_name": original_name,
                    "augmented_sample_name": augmented_name,
                    "augmentation_id": aug_id,
                    "is_original": False,
                    **params,
                }
            )
            augmented_rows.append(augmented_spectrum)
            augmented_metadata.append(new_record)

    X_aug = np.vstack(augmented_rows).astype(np.float32)
    metadata_aug = pd.DataFrame(augmented_metadata)
    metadata_aug["sample_name"] = metadata_aug["augmented_sample_name"]

    x_path = output_dir / "X_spectra_200_800_augmented.npy"
    meta_path = output_dir / "metadata_augmented.csv"
    targets_path = output_dir / "y_targets_augmented.csv"
    npz_path = output_dir / "water_quality_200_800_augmented.npz"
    summary_path = output_dir / "augmentation_summary.json"

    np.save(x_path, X_aug)
    metadata_aug.to_csv(meta_path, index=False, encoding="utf-8-sig")
    target_cols = [
        col
        for col in [
            "sample_name",
            "cod_mg_L",
            "no3_mg_L",
            "turbidity_ntu",
            "is_original",
            "source_sample_name",
        ]
        if col in metadata_aug.columns
    ]
    metadata_aug[target_cols].to_csv(targets_path, index=False, encoding="utf-8-sig")
    np.savez_compressed(
        npz_path,
        X=X_aug,
        wavelengths=wavelengths.astype(np.float32),
        sample_names=metadata_aug["sample_name"].to_numpy(dtype=object),
        source_sample_names=metadata_aug["source_sample_name"].to_numpy(dtype=object),
        cod=metadata_aug["cod_mg_L"].to_numpy(dtype=np.float32),
        no3=metadata_aug["no3_mg_L"].to_numpy(dtype=np.float32),
        turbidity=metadata_aug["turbidity_ntu"].to_numpy(dtype=np.float32),
        is_original=metadata_aug["is_original"].to_numpy(dtype=bool),
    )

    summary = {
        "source_npz": str(source_npz),
        "metadata_csv": str(metadata_csv),
        "only_complete_labels": bool(only_complete_labels),
        "original_sample_count": int(len(metadata)),
        "copies_per_sample": int(copies_per_sample),
        "total_sample_count": int(len(metadata_aug)),
        "wavelength_points": int(wavelengths.shape[0]),
        "seed": int(seed),
        "augmentation_parameters": {
            "scale_std": scale_std,
            "offset_ratio": offset_ratio,
            "slope_ratio": slope_ratio,
            "shift_max_nm": shift_max_nm,
            "noise_min_ratio": noise_min_ratio,
            "noise_max_ratio": noise_max_ratio,
            "amplitude_floor": amplitude_floor,
        },
        "outputs": {
            "feature_matrix_npy": str(x_path),
            "metadata_csv": str(meta_path),
            "targets_csv": str(targets_path),
            "dataset_npz": str(npz_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create conservative augmentations for 1D UV water-quality spectra."
    )
    parser.add_argument(
        "--source-npz",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "processed" / "water_quality_200_800.npz",
        help="Input npz exported by the preprocessing step.",
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "processed" / "metadata.csv",
        help="Metadata file used to select which samples to augment.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "processed" / "augmented",
        help="Directory used to save the augmented dataset.",
    )
    parser.add_argument(
        "--copies-per-sample",
        type=int,
        default=4,
        help="Number of synthetic spectra created from each original spectrum.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible augmentation.",
    )
    parser.add_argument(
        "--include-incomplete-labels",
        action="store_true",
        help="Include samples whose labels are incomplete.",
    )
    parser.add_argument("--scale-std", type=float, default=0.03, help="Std of multiplicative scaling.")
    parser.add_argument("--offset-ratio", type=float, default=0.02, help="Baseline offset as a ratio of per-sample std.")
    parser.add_argument("--slope-ratio", type=float, default=0.025, help="Baseline slope as a ratio of per-sample std.")
    parser.add_argument("--shift-max-nm", type=float, default=0.8, help="Maximum absolute wavelength shift in nm.")
    parser.add_argument("--noise-min-ratio", type=float, default=0.004, help="Minimum Gaussian noise ratio.")
    parser.add_argument("--noise-max-ratio", type=float, default=0.012, help="Maximum Gaussian noise ratio.")
    args = parser.parse_args()

    summary = build_augmented_dataset(
        source_npz=args.source_npz.resolve(),
        metadata_csv=args.metadata_csv.resolve(),
        output_dir=args.output_dir.resolve(),
        copies_per_sample=args.copies_per_sample,
        seed=args.seed,
        only_complete_labels=not args.include_incomplete_labels,
        scale_std=args.scale_std,
        offset_ratio=args.offset_ratio,
        slope_ratio=args.slope_ratio,
        shift_max_nm=args.shift_max_nm,
        noise_min_ratio=args.noise_min_ratio,
        noise_max_ratio=args.noise_max_ratio,
    )

    print("Spectral augmentation complete.")
    print(f"Original samples: {summary['original_sample_count']}")
    print(f"Copies per sample: {summary['copies_per_sample']}")
    print(f"Total samples: {summary['total_sample_count']}")
    print(f"Saved outputs to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
