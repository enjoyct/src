from __future__ import annotations

import argparse
from collections import Counter
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

LOW_WAVELENGTH = 200.0
HIGH_WAVELENGTH = 800.0
FILENAME_PATTERN = re.compile(
    r"^(?P<prefix>UV|UN)-A(?P<a>\d+)-B(?P<b>\d+)-D(?P<d>\d+)\.xlsx$",
    re.IGNORECASE,
)


def find_data_directories(root: Path) -> Tuple[Path, Path]:
    candidates = [path for path in root.iterdir() if path.is_dir()]
    if len(candidates) < 2:
        raise FileNotFoundError("Expected both a dataset directory and a label directory.")

    xlsx_counts = {
        path: len([item for item in path.iterdir() if item.is_file() and item.suffix.lower() == ".xlsx"])
        for path in candidates
    }
    usable_dirs = [path for path, count in xlsx_counts.items() if count > 0]
    if len(usable_dirs) < 2:
        raise FileNotFoundError("Could not find both spectral data and label spreadsheets.")

    dataset_dir = max(usable_dirs, key=lambda path: xlsx_counts[path])
    label_dir = min(usable_dirs, key=lambda path: xlsx_counts[path])
    return dataset_dir, label_dir


def natural_sort_key(path: Path) -> Tuple[int, int, int, int, str]:
    match = FILENAME_PATTERN.match(path.name)
    if not match:
        return (9, 999, 999, 999, path.name)
    prefix_rank = 0 if match.group("prefix").upper() == "UN" else 1
    return (
        prefix_rank,
        int(match.group("a")),
        int(match.group("b")),
        int(match.group("d")),
        path.name,
    )


def load_label_mapping(label_dir: Path) -> Tuple[pd.DataFrame, Dict[str, float], Dict[str, str]]:
    label_files = sorted(
        [
            path
            for path in label_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".xlsx" and not path.name.startswith("~$")
        ]
    )
    if not label_files:
        raise FileNotFoundError("No usable label spreadsheet found.")

    raw = pd.read_excel(label_files[0])
    mapping = raw.iloc[:, :3].copy()
    mapping.columns = ["code", "parameter", "value"]
    mapping["code"] = mapping["code"].astype(str).str.strip()
    mapping["parameter"] = mapping["parameter"].astype(str).str.strip()
    mapping["value"] = pd.to_numeric(mapping["value"], errors="coerce")
    mapping = mapping.replace({"code": {"nan": np.nan}, "parameter": {"nan": np.nan}})
    mapping = mapping.dropna(subset=["code", "parameter", "value"])
    mapping = mapping.drop_duplicates(subset=["code", "parameter", "value"]).reset_index(drop=True)

    inconsistent = (
        mapping.groupby("code")["value"].nunique().loc[lambda series: series > 1]
    )
    if not inconsistent.empty:
        raise ValueError(f"Found conflicting label definitions for codes: {list(inconsistent.index)}")

    code_to_value = mapping.set_index("code")["value"].to_dict()
    code_to_parameter = mapping.set_index("code")["parameter"].to_dict()
    return mapping, code_to_value, code_to_parameter


def read_trimmed_spectrum(file_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_excel(file_path)
    if df.shape[1] < 2:
        raise ValueError(f"{file_path.name} must contain at least two columns.")

    wavelength = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    absorbance = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    if wavelength.isna().any() or absorbance.isna().any():
        raise ValueError(f"{file_path.name} contains non-numeric wavelength or absorbance values.")
    if not wavelength.is_monotonic_increasing:
        raise ValueError(f"{file_path.name} wavelength axis is not increasing.")

    mask = (wavelength >= LOW_WAVELENGTH) & (wavelength <= HIGH_WAVELENGTH)
    trimmed_wavelength = wavelength.loc[mask].to_numpy(dtype=np.float32)
    trimmed_absorbance = absorbance.loc[mask].to_numpy(dtype=np.float32)
    if trimmed_wavelength.size == 0:
        raise ValueError(f"{file_path.name} has no data in the {LOW_WAVELENGTH}-{HIGH_WAVELENGTH} nm range.")
    return trimmed_wavelength, trimmed_absorbance


def parse_sample_codes(filename: str) -> Dict[str, str]:
    match = FILENAME_PATTERN.match(filename)
    if not match:
        raise ValueError(f"Unexpected filename format: {filename}")
    return {
        "sample_prefix": match.group("prefix").upper(),
        "cod_code": f"A{int(match.group('a'))}",
        "no3_code": f"B{int(match.group('b'))}",
        "turbidity_code": f"D{int(match.group('d'))}",
    }


def build_dataset(root: Path, output_dir: Path) -> Dict[str, object]:
    dataset_dir, label_dir = find_data_directories(root)
    label_mapping, code_to_value, code_to_parameter = load_label_mapping(label_dir)

    spectral_files = sorted(
        [path for path in dataset_dir.iterdir() if path.is_file() and path.suffix.lower() == ".xlsx"],
        key=natural_sort_key,
    )
    if not spectral_files:
        raise FileNotFoundError("No spectral spreadsheets were found.")

    wavelength_axis = None
    spectra: List[np.ndarray] = []
    metadata_rows: List[Dict[str, object]] = []
    unresolved_samples: List[str] = []
    original_point_count = None
    global_min_wave = None
    global_max_wave = None
    raw_column_names: List[str] | None = None
    raw_table_shape: List[int] | None = None
    prefix_counts: Counter[str] = Counter()
    cod_code_counts: Counter[str] = Counter()
    no3_code_counts: Counter[str] = Counter()
    turbidity_code_counts: Counter[str] = Counter()
    unique_code_triplets = set()

    for file_path in spectral_files:
        full_df = pd.read_excel(file_path)
        if original_point_count is None:
            original_point_count = int(full_df.shape[0])
            raw_table_shape = [int(full_df.shape[0]), int(full_df.shape[1])]
            raw_column_names = [str(col) for col in full_df.columns[:2].tolist()]

        raw_wavelength = pd.to_numeric(full_df.iloc[:, 0], errors="raise")
        global_min_wave = float(raw_wavelength.min()) if global_min_wave is None else min(global_min_wave, float(raw_wavelength.min()))
        global_max_wave = float(raw_wavelength.max()) if global_max_wave is None else max(global_max_wave, float(raw_wavelength.max()))

        trimmed_wavelength, trimmed_absorbance = read_trimmed_spectrum(file_path)
        if wavelength_axis is None:
            wavelength_axis = trimmed_wavelength
        elif wavelength_axis.shape != trimmed_wavelength.shape or not np.allclose(
            wavelength_axis,
            trimmed_wavelength,
            atol=1e-6,
        ):
            raise ValueError(f"Wavelength axis mismatch detected in {file_path.name}")

        codes = parse_sample_codes(file_path.name)
        prefix_counts[codes["sample_prefix"]] += 1
        cod_code_counts[codes["cod_code"]] += 1
        no3_code_counts[codes["no3_code"]] += 1
        turbidity_code_counts[codes["turbidity_code"]] += 1
        unique_code_triplets.add((codes["cod_code"], codes["no3_code"], codes["turbidity_code"]))
        cod_value = code_to_value.get(codes["cod_code"])
        no3_value = code_to_value.get(codes["no3_code"])
        turbidity_value = code_to_value.get(codes["turbidity_code"])
        label_complete = all(value is not None for value in (cod_value, no3_value, turbidity_value))
        if not label_complete:
            unresolved_samples.append(file_path.name)

        spectra.append(trimmed_absorbance)
        metadata_rows.append(
            {
                "sample_name": file_path.name,
                "sample_prefix": codes["sample_prefix"],
                "cod_code": codes["cod_code"],
                "no3_code": codes["no3_code"],
                "turbidity_code": codes["turbidity_code"],
                "cod_mg_L": np.nan if cod_value is None else float(cod_value),
                "no3_mg_L": np.nan if no3_value is None else float(no3_value),
                "turbidity_ntu": np.nan if turbidity_value is None else float(turbidity_value),
                "label_complete": bool(label_complete),
            }
        )

    X = np.vstack(spectra).astype(np.float32)
    metadata = pd.DataFrame(metadata_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    wavelengths_path = output_dir / "wavelengths_200_800.csv"
    label_mapping_path = output_dir / "label_mapping.csv"
    metadata_path = output_dir / "metadata.csv"
    feature_matrix_path = output_dir / "X_spectra_200_800.npy"
    targets_path = output_dir / "y_targets.csv"
    combined_csv_path = output_dir / "dataset_200_800.csv"
    npz_path = output_dir / "water_quality_200_800.npz"
    summary_path = output_dir / "preprocess_summary.json"

    pd.DataFrame({"wavelength_nm": wavelength_axis}).to_csv(wavelengths_path, index=False, encoding="utf-8-sig")
    label_mapping.to_csv(label_mapping_path, index=False, encoding="utf-8-sig")
    metadata.to_csv(metadata_path, index=False, encoding="utf-8-sig")
    np.save(feature_matrix_path, X)
    metadata[
        [
            "sample_name",
            "cod_mg_L",
            "no3_mg_L",
            "turbidity_ntu",
            "label_complete",
        ]
    ].to_csv(targets_path, index=False, encoding="utf-8-sig")

    spectral_columns = [f"abs_{wave:.3f}" for wave in wavelength_axis]
    combined_dataset = pd.concat(
        [metadata, pd.DataFrame(X, columns=spectral_columns)],
        axis=1,
    )
    combined_dataset.to_csv(combined_csv_path, index=False, encoding="utf-8-sig")

    np.savez_compressed(
        npz_path,
        X=X,
        wavelengths=wavelength_axis.astype(np.float32),
        sample_names=metadata["sample_name"].to_numpy(dtype=object),
        cod=metadata["cod_mg_L"].to_numpy(dtype=np.float32),
        no3=metadata["no3_mg_L"].to_numpy(dtype=np.float32),
        turbidity=metadata["turbidity_ntu"].to_numpy(dtype=np.float32),
        label_complete=metadata["label_complete"].to_numpy(dtype=bool),
    )

    parameter_levels = (
        label_mapping.groupby("parameter")["code"].nunique().to_dict()
        if not label_mapping.empty
        else {}
    )
    summary = {
        "root_dir": str(root),
        "dataset_dir": str(dataset_dir),
        "label_dir": str(label_dir),
        "spectra_file_count": int(len(spectral_files)),
        "labeled_sample_count": int(metadata["label_complete"].sum()),
        "unresolved_label_count": int((~metadata["label_complete"]).sum()),
        "unresolved_label_samples": unresolved_samples,
        "raw_table_shape_first_file": raw_table_shape,
        "raw_first_two_column_names": raw_column_names,
        "original_points_per_sample": int(original_point_count),
        "trimmed_points_per_sample": int(X.shape[1]),
        "removed_points_per_sample": int(original_point_count - X.shape[1]),
        "wavelength_range_raw_nm": [global_min_wave, global_max_wave],
        "wavelength_range_trimmed_nm": [float(wavelength_axis[0]), float(wavelength_axis[-1])],
        "sample_prefix_counts": dict(sorted(prefix_counts.items())),
        "cod_code_counts": dict(sorted(cod_code_counts.items())),
        "no3_code_counts": dict(sorted(no3_code_counts.items())),
        "turbidity_code_counts": dict(sorted(turbidity_code_counts.items())),
        "unique_code_triplet_count": int(len(unique_code_triplets)),
        "all_target_triplets_unique": bool(len(unique_code_triplets) == len(spectral_files)),
        "parameter_level_count": parameter_levels,
        "code_parameter_mapping": {
            key: code_to_parameter[key] for key in sorted(code_to_parameter)
        },
        "outputs": {
            "wavelengths": str(wavelengths_path),
            "label_mapping": str(label_mapping_path),
            "metadata": str(metadata_path),
            "feature_matrix_npy": str(feature_matrix_path),
            "targets_csv": str(targets_path),
            "dataset_csv": str(combined_csv_path),
            "dataset_npz": str(npz_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Trim raw UV spectra to 200-800 nm and export training-ready files."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Project root directory that contains the raw spectral folder and the label folder.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory used to save processed outputs. Defaults to <root>/processed.",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    output_dir = (args.output_dir or (root / "processed")).resolve()
    summary = build_dataset(root, output_dir)

    print("Preprocessing complete.")
    print(f"Spectra files: {summary['spectra_file_count']}")
    print(f"Labeled samples: {summary['labeled_sample_count']}")
    print(f"Unresolved labels: {summary['unresolved_label_count']}")
    print(f"Trimmed feature length: {summary['trimmed_points_per_sample']}")
    if summary["unresolved_label_samples"]:
        print("Samples with unresolved labels:")
        for sample_name in summary["unresolved_label_samples"]:
            print(f"  - {sample_name}")
    print(f"Saved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
