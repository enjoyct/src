# GUI App Manual

## 1. Overview

This GUI is used for multi-parameter water quality prediction from `200-800 nm` UV-Vis spectra.

The default inference backend is now:

`saved_models/final_cnn1d_weighted_l1_ensemble/`

This backend corresponds to the current final project model:

1. `CNN1D`
2. `L1` loss
3. Target weighting `target_weights = [0.8, 1.25, 1.5]`
4. `5`-seed ensemble inference

## 2. Launch

Run from the project root:

```powershell
conda activate pytorch
python water_quality_gui.py
```

## 3. Interface Structure

The application contains:

1. Welcome page
2. Main interface

The main interface contains `4` tabs:

1. `Single Prediction`
2. `Spectrum`
3. `Batch Prediction`
4. `Model Performance`

## 4. Single Prediction

This tab provides:

1. `COD / NO3 / Turbidity` predictions
2. Actual values and absolute errors when filename labels can be parsed
3. Inference mode switching
4. Error-level color grading

Available inference modes:

1. `CNN1D Weighted-L1 5-Seed Ensemble (Recommended)`
2. `CNN1D Seed 42 / 52 / 62 / 72 / 82`

## 5. Spectrum Tab

This tab shows:

1. Raw spectrum
2. Highlighted valid range `200-800 nm`
3. Trimmed valid-band spectrum
4. Prediction summary text
5. File and mode information

## 6. Batch Prediction

This tab provides:

1. Folder-level prediction table
2. `MAE` statistics for labeled samples
3. Absolute error histograms
4. Excel export
5. Progress bar and current file status

Exported sheets:

1. `predictions`
2. `summary`

## 7. Model Performance

This tab displays:

1. Comparison table for `PLSR / SVR / CNN1D / CNN1D + Attention`
2. Final `CNN1D` target-wise metric table
3. Test-set mean `RMSE` bar chart
4. Test-set mean `R²` bar chart

The final `CNN1D` row uses the official result basis:

`weighted_l1_target_weight_5seed_mean`

Data sources:

1. `results/final_summary/model_comparison_table.csv`
2. `results/final_summary/final_cnn1d_target_metrics.csv`
3. `results/final_summary/final_cnn1d_config.json`

## 8. Input Requirements

Supported input format:

`xlsx`

Default column usage:

1. Column 1: wavelength
2. Column 2: absorbance

If the wavelength grid differs from the training grid, the GUI interpolates automatically.

## 9. Filename Parsing

If the filename matches patterns such as:

```text
UN-A0-B0-D1.xlsx
UV-A6-B0-D11.xlsx
```

the GUI can parse actual labels for:

1. `COD`
2. `NO3`
3. `Turbidity`

If parsing fails, prediction still works, but actual-value and error statistics are not shown.

## 10. Current Backend Notes

Compared with the earlier GUI version, the current version is aligned with the updated final experiment pipeline:

1. The default backend switched from the old 3-seed ensemble to the new weighted `5`-seed ensemble.
2. Final result tables now use the latest weighted-L1 summary.
3. Welcome-page highlights now match the latest thesis conclusion.
4. The GUI backend and displayed metrics are consistent with the latest `results/final_summary/` files.

## 11. Related Files

1. Main program: `water_quality_gui.py`
2. Saved inference models: `saved_models/final_cnn1d_weighted_l1_ensemble/`
3. Final result tables: `results/final_summary/`
4. Chinese manual: `GUI_USER_MANUAL.md`
