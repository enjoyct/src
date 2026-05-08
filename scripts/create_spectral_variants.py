from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.signal import savgol_filter


def snv_transform(X: np.ndarray) -> np.ndarray:
    row_mean = X.mean(axis=1, keepdims=True)
    row_std = X.std(axis=1, keepdims=True)
    row_std[row_std < 1e-6] = 1.0
    return ((X - row_mean) / row_std).astype(np.float32)


def savgol_smooth(X: np.ndarray, window_length: int, polyorder: int) -> np.ndarray:
    return savgol_filter(
        X,
        window_length=window_length,
        polyorder=polyorder,
        deriv=0,
        axis=1,
        mode="interp",
    ).astype(np.float32)


def savgol_derivative(
    X: np.ndarray,
    wavelengths: np.ndarray,
    window_length: int,
    polyorder: int,
    deriv: int,
) -> np.ndarray:
    delta = float(np.mean(np.diff(wavelengths)))
    return savgol_filter(
        X,
        window_length=window_length,
        polyorder=polyorder,
        deriv=deriv,
        delta=delta,
        axis=1,
        mode="interp",
    ).astype(np.float32)


def apply_variant(X: np.ndarray, wavelengths: np.ndarray, variant: str) -> np.ndarray:
    variant = variant.strip().lower()
    if variant == "raw":
        return X.astype(np.float32)
    if variant == "sg_smooth":
        return savgol_smooth(X, window_length=15, polyorder=3)
    if variant == "snv":
        return snv_transform(X)
    if variant == "sg_smooth_snv":
        return snv_transform(savgol_smooth(X, window_length=15, polyorder=3))
    if variant == "sg_first_derivative":
        return savgol_derivative(X, wavelengths, window_length=17, polyorder=3, deriv=1)
    if variant == "sg_first_derivative_snv":
        return snv_transform(savgol_derivative(X, wavelengths, window_length=17, polyorder=3, deriv=1))
    raise ValueError(f"Unsupported variant: {variant}")


def save_variant_npz(source_npz: Path, output_npz: Path, variant: str) -> Dict[str, object]:
    data = np.load(source_npz, allow_pickle=True)
    X = data["X"].astype(np.float32)
    wavelengths = data["wavelengths"].astype(np.float32)
    X_variant = apply_variant(X, wavelengths, variant=variant)

    payload: Dict[str, np.ndarray] = {
        "X": X_variant,
        "wavelengths": wavelengths,
    }
    for key in data.files:
        if key in payload:
            continue
        payload[key] = data[key]

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_npz, **payload)
    return {
        "source_npz": str(source_npz),
        "output_npz": str(output_npz),
        "variant": variant,
        "sample_count": int(X_variant.shape[0]),
        "feature_length": int(X_variant.shape[1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create spectral preprocessing variants for base and augmented datasets.")
    parser.add_argument(
        "--base-npz",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "processed" / "water_quality_200_800.npz",
        help="Base dataset npz.",
    )
    parser.add_argument(
        "--augmented-npz",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "processed" / "augmented" / "water_quality_200_800_augmented.npz",
        help="Augmented dataset npz.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "processed" / "variants",
        help="Root directory used to save variant datasets.",
    )
    parser.add_argument(
        "--variants",
        type=str,
        default="raw,sg_smooth,snv,sg_smooth_snv,sg_first_derivative,sg_first_derivative_snv",
        help="Comma-separated list of variant names.",
    )
    args = parser.parse_args()

    variant_names = [item.strip() for item in args.variants.split(",") if item.strip()]
    if not variant_names:
        raise ValueError("At least one variant must be provided.")

    summaries: List[Dict[str, object]] = []
    for variant in variant_names:
        variant_dir = args.output_root.resolve() / variant
        base_output = variant_dir / "water_quality_200_800.npz"
        aug_output = variant_dir / "water_quality_200_800_augmented.npz"

        summaries.append(save_variant_npz(args.base_npz.resolve(), base_output, variant))
        summaries.append(save_variant_npz(args.augmented_npz.resolve(), aug_output, variant))

    summary_path = args.output_root.resolve() / "variant_generation_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Spectral variant generation complete.")
    for variant in variant_names:
        print(f"Created variant: {variant}")


if __name__ == "__main__":
    main()
