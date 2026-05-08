from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run_command(cmd, cwd: Path) -> None:
    print("Running:", " ".join(str(part) for part in cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full modeling pipeline for water-quality prediction.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed used for data splitting and deep learning.")
    parser.add_argument("--epochs", type=int, default=120, help="Maximum epochs for deep learning models.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for deep learning models.")
    parser.add_argument("--cv-folds", type=int, default=5, help="Cross-validation folds for traditional models.")
    parser.add_argument("--disable-augmentation", action="store_true", help="Disable training-set augmentation for deep learning models.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    python_exe = sys.executable

    split_cmd = [
        python_exe,
        str(root / "scripts" / "create_data_split.py"),
        "--seed",
        str(args.seed),
    ]
    traditional_cmd = [
        python_exe,
        str(root / "scripts" / "train_traditional_models.py"),
        "--split-csv",
        str(root / "processed" / "splits" / f"split_seed{args.seed}.csv"),
        "--cv-folds",
        str(args.cv_folds),
    ]
    deep_cmd = [
        python_exe,
        str(root / "scripts" / "train_deep_models.py"),
        "--split-csv",
        str(root / "processed" / "splits" / f"split_seed{args.seed}.csv"),
        "--seed",
        str(args.seed),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
    ]
    if args.disable_augmentation:
        deep_cmd.append("--disable-augmentation")

    run_command(split_cmd, root)
    run_command(traditional_cmd, root)
    run_command(deep_cmd, root)

    print("Full modeling pipeline complete.")
    print(f"Traditional results: {root / 'results' / 'traditional'}")
    print(f"Deep learning results: {root / 'results' / 'deep_learning'}")


if __name__ == "__main__":
    main()
