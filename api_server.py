# api_server.py
#python -m uvicorn api_server:app --host 0.0.0.0 --port 8000
"""水质检测模型预测 API 服务"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# 项目根目录（与本文件同级）
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

from deep_modeling import build_model
from classification_modeling import build_classifier, load_label_schema


# ═══════════ 常量 ═══════════
TARGET_KEYS = ["COD", "NO3", "浊度"]
CLASSIFICATION_TARGET_NAME_MAP = {"COD": "COD", "NO3": "NO3", "浊度": "Turbidity"}


# ═══════════ PredictionEngine（已添加 sample_name 参数） ═══════════
class PredictionEngine:
    def __init__(self, root: Path):
        self.root = root
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        classification_dir = root / "saved_models" / "final_cnn1d_classification_ensemble_grade_tol3"
        preferred_dir      = root / "saved_models" / "final_cnn1d_weighted_l1_ensemble"
        fallback_dir       = root / "saved_models" / "final_cnn1d_ensemble"
        if classification_dir.exists():
            self.saved_model_dir = classification_dir
        else:
            self.saved_model_dir = preferred_dir if preferred_dir.exists() else fallback_dir

        self.metadata = json.loads((self.saved_model_dir / "model_metadata.json").read_text(encoding="utf-8"))
        self.is_classifier = str(self.metadata.get("model_type", "")).endswith("classifier_ensemble")

        self.wavelengths = pd.read_csv(root / "processed" / "wavelengths_200_800.csv")["wavelength_nm"].to_numpy(dtype=np.float32)
        self.label_map = self._load_label_map()
        self.label_schema = load_label_schema(root / "processed" / "label_mapping.csv") if self.is_classifier else None

        stats = self._load_standardization_stats()
        self.x_mean, self.x_std = stats[0], stats[1]
        self.y_mean, self.y_std = (None, None) if self.is_classifier else (stats[2], stats[3])

        self.models = self._load_models()
        self.recommended_mode_label = f"{self.get_recommended_backend_name()} (推荐)"
        self.mode_labels = [self.recommended_mode_label] + [f"CNN1D Seed {seed}" for seed in self.metadata["seeds"]]

    def _load_label_map(self) -> Dict[str, float]:
        df = pd.read_csv(self.root / "processed" / "label_mapping.csv")
        return dict(zip(df["code"].astype(str), df["value"].astype(float)))

    def _load_standardization_stats(self):
        if self.is_classifier:
            first_seed = self.metadata["seeds"][0]
            stats_path = self.saved_model_dir / f"seed_{first_seed}" / "standardization_stats.npz"
            stats = np.load(stats_path)
            empty = np.zeros((1, 3), dtype=np.float32)
            return stats["x_mean"].astype(np.float32), stats["x_std"].astype(np.float32), empty, empty
        else:
            data_npz = np.load(self.root / "processed" / "water_quality_200_800.npz", allow_pickle=True)
            split_df = pd.read_csv(self.root / "processed" / "splits" / "split_seed42.csv")
            train_names = split_df.loc[split_df["split"] == "train", "sample_name"].astype(str).tolist()
            name_to_index = {str(name): idx for idx, name in enumerate(data_npz["sample_names"])}
            indices = [name_to_index[name] for name in train_names]

            X_train = data_npz["X"][indices].astype(np.float32)
            y_train = np.stack([
                data_npz["cod"][indices],
                data_npz["no3"][indices],
                data_npz["turbidity"][indices],
            ], axis=1).astype(np.float32)

            x_mean = X_train.mean(axis=0, keepdims=True)
            x_std = X_train.std(axis=0, keepdims=True)
            x_std[x_std < 1e-6] = 1.0
            y_mean = y_train.mean(axis=0, keepdims=True)
            y_std = y_train.std(axis=0, keepdims=True)
            y_std[y_std < 1e-6] = 1.0
            return x_mean, x_std, y_mean, y_std

    def _load_models(self) -> Dict[str, torch.nn.Module]:
        model_config = self.metadata["model_config"]
        models: Dict[str, torch.nn.Module] = {}
        for seed in self.metadata["seeds"]:
            if self.is_classifier:
                model = build_classifier(
                    input_length=len(self.wavelengths),
                    model_config=model_config,
                    schema=self.label_schema,
                ).to(self.device)
                state_path = self.saved_model_dir / f"seed_{seed}" / "cnn1d_classifier_best.pt"
            else:
                model = build_model("cnn1d", input_length=len(self.wavelengths), model_config=model_config).to(self.device)
                state_path = self.saved_model_dir / f"seed_{seed}" / "cnn1d_best.pt"
            state_dict = torch.load(state_path, map_location=self.device, weights_only=True)
            model.load_state_dict(state_dict)
            model.eval()
            models[f"seed_{seed}"] = model
        return models

    def get_recommended_backend_name(self) -> str:
        return str(self.metadata.get("display_name", self.saved_model_dir.name))

    def _mode_key_to_models(self, mode_label: str) -> List[torch.nn.Module]:
        if mode_label == self.recommended_mode_label or "Ensemble" in mode_label:
            return list(self.models.values())
        seed = mode_label.split()[-1]
        return [self.models[f"seed_{seed}"]]

    def _read_spectrum(self, file_path: Path):
        df = pd.read_excel(file_path)
        wave = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy(dtype=np.float64)
        absorb = pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy(dtype=np.float64)
        valid = ~(np.isnan(wave) | np.isnan(absorb))
        wave = wave[valid]; absorb = absorb[valid]
        if wave.size == 0:
            raise ValueError("输入文件没有可用的数值光谱数据。")
        order = np.argsort(wave)
        wave = wave[order]; absorb = absorb[order]
        mask = (wave >= 200.0) & (wave <= 800.0)
        trimmed_wave = wave[mask]; trimmed_absorb = absorb[mask]
        if trimmed_wave.size < 10:
            raise ValueError("200-800 nm 范围内的数据点不足。")
        model_input = np.interp(self.wavelengths, trimmed_wave, trimmed_absorb).astype(np.float32)
        return {
            "raw_wave": wave, "raw_absorb": absorb,
            "trimmed_wave": trimmed_wave, "trimmed_absorb": trimmed_absorb,
            "model_input": model_input, "valid_points": int(trimmed_wave.size),
        }

    def predict_file(
        self, file_path: Path, mode_label: str, sample_name: Optional[str] = None
    ):
        """sample_name: 用于解析真实标签的原始文件名，若未提供则使用 file_path.name"""
        spectrum = self._read_spectrum(file_path)
        x = ((spectrum["model_input"][None, :] - self.x_mean) / self.x_std).astype(np.float32)
        tensor = torch.tensor(x[:, None, :], dtype=torch.float32, device=self.device)

        prediction_codes = None
        confidence_map = None
        if self.is_classifier:
            prob_lists = [[], [], []]
            with torch.no_grad():
                for model in self._mode_key_to_models(mode_label):
                    logits = model(tensor)
                    for idx, output in enumerate(logits):
                        prob_lists[idx].append(torch.softmax(output, dim=1).cpu().numpy()[0])
            prediction_map = {}
            prediction_codes = {}
            confidence_map = {}
            for idx, target in enumerate(TARGET_KEYS):
                mean_prob = np.mean(np.stack(prob_lists[idx], axis=0), axis=0)
                class_index = int(np.argmax(mean_prob))
                schema_target = CLASSIFICATION_TARGET_NAME_MAP[target]
                code = self.label_schema["class_codes"][schema_target][class_index]
                value = float(self.label_schema["class_values"][schema_target][class_index])
                prediction_codes[target] = code
                prediction_map[target] = value
                confidence_map[target] = float(mean_prob[class_index])
        else:
            preds = []
            with torch.no_grad():
                for model in self._mode_key_to_models(mode_label):
                    pred = model(tensor).cpu().numpy()
                    preds.append(pred)
            pred_norm = np.mean(np.stack(preds, axis=0), axis=0)
            pred = (pred_norm * self.y_std + self.y_mean).reshape(-1)
            prediction_map = {"COD": float(pred[0]), "NO3": float(pred[1]), "浊度": float(pred[2])}

        # 使用原始文件名解析真实值
        name_to_parse = sample_name if sample_name else file_path.name
        actual_map = self._parse_actuals(name_to_parse)
        actual_codes = self._parse_actual_codes(name_to_parse)
        error_map = None
        if actual_map is not None:
            error_map = {k: abs(prediction_map[k] - actual_map[k]) for k in TARGET_KEYS}
        exact_match_map = None
        grade_tolerance_map = None
        if prediction_codes is not None and actual_codes is not None:
            exact_match_map = {k: prediction_codes[k] == actual_codes[k] for k in TARGET_KEYS}
            grade_tolerance_map = {
                k: abs(int(prediction_codes[k][1:]) - int(actual_codes[k][1:]))
                for k in TARGET_KEYS
            }

        return {
            "file_name": name_to_parse,  # 始终使用原始文件名
            "mode_label": mode_label,
            "predictions": prediction_map,
            "prediction_codes": prediction_codes,
            "prediction_confidence": confidence_map,
            "actuals": actual_map,
            "actual_codes": actual_codes,
            "errors": error_map,
            "exact_matches": exact_match_map,
            "grade_tolerances": grade_tolerance_map,
            "raw_wave": spectrum["raw_wave"].tolist(),
            "raw_absorb": spectrum["raw_absorb"].tolist(),
            "trimmed_wave": spectrum["trimmed_wave"].tolist(),
            "trimmed_absorb": spectrum["trimmed_absorb"].tolist(),
            "valid_points": spectrum["valid_points"],
        }

    def _parse_actuals(self, filename: str):
        m = re.match(r"^(?:UV|UN)-A(\d+)-B(\d+)-D(\d+)\.xlsx$", filename, re.IGNORECASE)
        if not m:
            return None
        codes = {
            "COD": f"A{int(m.group(1))}",
            "NO3": f"B{int(m.group(2))}",
            "浊度": f"D{int(m.group(3))}",
        }
        actuals = {}
        for target, code in codes.items():
            val = self.label_map.get(code)
            if val is None:
                return None
            actuals[target] = float(val)
        return actuals

    def _parse_actual_codes(self, filename: str):
        m = re.match(r"^(?:UV|UN)-A(\d+)-B(\d+)-D(\d+)\.xlsx$", filename, re.IGNORECASE)
        if not m:
            return None
        return {
            "COD": f"A{int(m.group(1))}",
            "NO3": f"B{int(m.group(2))}",
            "浊度": f"D{int(m.group(3))}",
        }


# ═══════════ FastAPI 应用 ═══════════
app = FastAPI(title="水质检测模型预测 API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    engine = PredictionEngine(ROOT)
    print(f"✅ 模型引擎加载成功：{engine.get_recommended_backend_name()}")
except Exception as e:
    engine = None
    print(f"❌ 模型初始化失败：{e}")


class SinglePredictionResponse(BaseModel):
    file_name: str
    mode_label: str
    predictions: Dict[str, float]
    prediction_codes: Optional[Dict[str, str]] = None
    prediction_confidence: Optional[Dict[str, float]] = None
    actuals: Optional[Dict[str, float]] = None
    actual_codes: Optional[Dict[str, str]] = None
    errors: Optional[Dict[str, float]] = None
    exact_matches: Optional[Dict[str, bool]] = None
    grade_tolerances: Optional[Dict[str, int]] = None
    raw_wave: List[float]
    raw_absorb: List[float]
    trimmed_wave: List[float]
    trimmed_absorb: List[float]
    valid_points: int


@app.get("/")
async def root():
    if engine is None:
        return {"status": "error", "message": "模型引擎未正确加载"}
    return {
        "status": "ok",
        "engine_name": engine.get_recommended_backend_name(),
        "is_classifier": engine.is_classifier,
        "device": str(engine.device),
    }


@app.post("/predict/single", response_model=SinglePredictionResponse)
async def predict_single(
    file: UploadFile = File(...),
    mode: str = Form("ensemble"),
):
    if engine is None:
        raise HTTPException(status_code=500, detail="模型服务未就绪")
    if not file.filename.lower().endswith(".xlsx"):
        raise HTTPException(status_code=400, detail="只支持 .xlsx 文件")

    # 映射模式标签
    available = engine.mode_labels
    selected = next((lbl for lbl in available if mode.lower() in lbl.lower()), engine.recommended_mode_label)

    with NamedTemporaryFile(delete=False, suffix=".xlsx") as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)

    try:
        result = engine.predict_file(tmp_path, selected, sample_name=file.filename)
        return SinglePredictionResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/predict/batch")
async def predict_batch(
    files: List[UploadFile] = File(...),
    mode: str = Form("ensemble"),
):
    if engine is None:
        raise HTTPException(status_code=500, detail="模型服务未就绪")

    available = engine.mode_labels
    selected = next((lbl for lbl in available if mode.lower() in lbl.lower()), engine.recommended_mode_label)

    results = []
    summary = {"sample_count": 0, "labeled_sample_count": 0}
    errors_list = {"COD": [], "NO3": [], "浊度": []}

    for file in files:
        if not file.filename.lower().endswith(".xlsx"):
            continue
        with NamedTemporaryFile(delete=False, suffix=".xlsx") as tmp:
            tmp.write(await file.read())
            tmp_path = Path(tmp.name)
        try:
            res = engine.predict_file(tmp_path, selected, sample_name=file.filename)
            results.append(res)
            summary["sample_count"] += 1
            if res["errors"] is not None:
                summary["labeled_sample_count"] += 1
                for key in TARGET_KEYS:
                    errors_list[key].append(res["errors"][key])
        except Exception as e:
            print(f"处理 {file.filename} 失败: {e}")
        finally:
            tmp_path.unlink(missing_ok=True)

    if summary["labeled_sample_count"] > 0:
        summary["MAE_COD"] = float(np.mean(errors_list["COD"]))
        summary["MAE_NO3"] = float(np.mean(errors_list["NO3"]))
        summary["MAE_浊度"] = float(np.mean(errors_list["浊度"]))
    else:
        summary["note"] = "文件名无法解析真实标签，未计算误差统计"

    return {"results": results, "summary": summary}