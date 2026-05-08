from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import pandas as pd
import torch
from matplotlib import font_manager
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtCore import QAbstractTableModel, QModelIndex, Qt
from PyQt5.QtGui import QColor, QFont
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QGraphicsDropShadowEffect,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QSplitter,
    QStackedWidget,
    QTableView,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

ROOT = Path(__file__).resolve().parent
try:
    from scripts.deep_modeling import build_model
    from scripts.classification_modeling import build_classifier, load_label_schema
except ModuleNotFoundError:
    sys.path.insert(0, str(ROOT / 'scripts'))
    from deep_modeling import build_model  # noqa: E402
    from classification_modeling import build_classifier, load_label_schema  # noqa: E402

FILENAME_PATTERN = re.compile(r'^(?:UV|UN)-A(?P<a>\d+)-B(?P<b>\d+)-D(?P<d>\d+)\.xlsx$', re.IGNORECASE)
TARGET_KEYS = ['COD', 'NO3', '浊度']
TARGET_TO_COL = {'COD': 'cod', 'NO3': 'no3', '浊度': 'turbidity'}
PRIMARY_COLOR = '#116A71'
PRIMARY_DARK = '#0A4F56'
SECONDARY_COLOR = '#D97A54'
SECONDARY_DARK = '#B65F3B'
ACCENT_COLOR = '#DFF6F3'
ACCENT_GOLD = '#F4C66A'
BG_COLOR = '#EEF5F3'
CARD_COLOR = '#FFFFFF'
PANEL_COLOR = '#F7FBFA'
TEXT_DARK = '#172B2D'
TEXT_MUTED = '#647574'
GRID_COLOR = '#D7E2DF'
SUCCESS_COLOR = '#13795B'
INFO_COLOR = '#315C9B'
WARN_COLOR = '#B76E00'
RISK_COLOR = '#B3261E'
NEUTRAL_COLOR = '#75817F'
SHADOW_COLOR = 'rgba(18, 52, 56, 0.12)'
TARGET_METRIC_NAME_MAP = {'COD': 'cod_mg_L', 'NO3': 'no3_mg_L', '浊度': 'turbidity_ntu'}
CLASSIFICATION_TARGET_NAME_MAP = {'COD': 'COD', 'NO3': 'NO3', '浊度': 'Turbidity'}
CLASSIFICATION_PREFIX_MAP = {'COD': 'cod', 'NO3': 'no3', '浊度': 'turbidity'}


def _pick_matplotlib_font() -> str:
    candidates = [
        'Microsoft YaHei UI',
        'Microsoft YaHei',
        'SimHei',
        'Microsoft JhengHei',
        'FangSong',
        'STSong',
    ]
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    return 'DejaVu Sans'


MATPLOTLIB_FONT = _pick_matplotlib_font()
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = [
    MATPLOTLIB_FONT,
    'Microsoft YaHei UI',
    'Microsoft YaHei',
    'SimHei',
    'DejaVu Sans',
]
matplotlib.rcParams['axes.unicode_minus'] = False


class DataFrameModel(QAbstractTableModel):
    def __init__(self, frame: Optional[pd.DataFrame] = None):
        super().__init__()
        self._frame = frame if frame is not None else pd.DataFrame()

    def set_frame(self, frame: pd.DataFrame) -> None:
        self.beginResetModel()
        self._frame = frame.copy()
        self.endResetModel()

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._frame)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._frame.columns)

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole):
        if not index.isValid():
            return None
        value = self._frame.iat[index.row(), index.column()]
        if role == Qt.DisplayRole:
            if pd.isna(value):
                return ''
            if isinstance(value, float):
                return f'{value:.4f}'
            return str(value)
        if role == Qt.TextAlignmentRole:
            return int(Qt.AlignCenter)
        return None

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal:
            return str(self._frame.columns[section])
        return str(section + 1)


class PlotCanvas(FigureCanvas):
    def __init__(self, width: float = 5.0, height: float = 4.0, dpi: int = 100):
        self.figure = Figure(figsize=(width, height), dpi=dpi, facecolor=CARD_COLOR)
        self.figure.set_tight_layout(True)
        super().__init__(self.figure)


def style_axis(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.24, color=GRID_COLOR)
    ax.set_facecolor('#FCFEFE')
    for spine in ax.spines.values():
        spine.set_color('#D7E8E5')


def card_style(border_color: str, bg_color: str = CARD_COLOR) -> str:
    return f'background: {bg_color}; border-radius: 16px; border: 1px solid {border_color};'


def panel_style(border_color: str = '#D9E6E2', bg_color: str = CARD_COLOR) -> str:
    return (
        f'background: {bg_color};'
        f'border-radius: 18px;'
        f'border: 1px solid {border_color};'
    )


def soft_gradient_card() -> str:
    return (
        'background: qlineargradient('
        'x1:0, y1:0, x2:1, y2:1, '
        f'stop:0 {CARD_COLOR}, stop:0.62 #F7FCFB, stop:1 #EEF8F6'
        ');'
        'border-radius: 24px;'
        'border: 1px solid #D7E7E3;'
    )


def button_style(kind: str = 'ghost') -> str:
    if kind == 'primary':
        return (
            f'QPushButton {{'
            f'background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {PRIMARY_COLOR}, stop:1 {SECONDARY_COLOR});'
            f'color: white; border: 1px solid {PRIMARY_COLOR}; border-radius: 12px; '
            'padding: 10px 18px; font-size: 14px; font-weight: 700;'
            '}'
            f'QPushButton:hover {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {PRIMARY_DARK}, stop:1 {SECONDARY_DARK}); }}'
            'QPushButton:pressed { padding-top: 11px; padding-bottom: 9px; }'
        )
    if kind == 'secondary':
        return (
            f'QPushButton {{'
            'background: #FFF7F1;'
            f'color: {SECONDARY_DARK}; border: 1px solid #F1C7AE; border-radius: 12px; '
            'padding: 10px 18px; font-size: 13px; font-weight: 700;'
            '}'
            'QPushButton:hover { background: #FEEEDF; border-color: #E7AE87; }'
            'QPushButton:pressed { background: #FDE4D2; }'
        )
    return (
        f'QPushButton {{'
        'background: rgba(255, 255, 255, 0.94);'
        f'color: {TEXT_DARK}; border: 1px solid #D5E3DF; border-radius: 12px; '
        'padding: 10px 16px; font-size: 13px; font-weight: 700;'
        '}'
        f'QPushButton:hover {{ border-color: {PRIMARY_COLOR}; color: {PRIMARY_COLOR}; background: #F8FCFB; }}'
        'QPushButton:pressed { background: #EDF6F4; }'
    )


def apply_shadow(widget: QWidget, blur: int = 28, y_offset: int = 8) -> None:
    shadow = QGraphicsDropShadowEffect(widget)
    shadow.setBlurRadius(blur)
    shadow.setOffset(0, y_offset)
    shadow.setColor(QColor(18, 52, 56, 28))
    widget.setGraphicsEffect(shadow)


def build_info_block(title: str, body: str, tint: str = '#F7FBFA') -> QFrame:
    block = QFrame()
    block.setStyleSheet(f'background: {tint}; border-radius: 16px; border: 1px solid #DDE7E4;')
    layout = QVBoxLayout(block)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(6)
    heading = QLabel(title)
    heading.setStyleSheet(f'font-size: 13px; font-weight: 800; color: {TEXT_DARK};')
    content = QLabel(body)
    content.setWordWrap(True)
    content.setStyleSheet(f'font-size: 12px; color: {TEXT_MUTED}; line-height: 1.5;')
    layout.addWidget(heading)
    layout.addWidget(content)
    return block


def grade_from_error(error_value: Optional[float], rmse_reference: Optional[float]) -> Dict[str, str]:
    if error_value is None or rmse_reference is None or rmse_reference <= 0:
        return {
            'label': '待比对',
            'color': NEUTRAL_COLOR,
            'background': '#F3F7F6',
            'border': '#D6E2DF',
        }
    ratio = error_value / rmse_reference
    if ratio <= 0.5:
        return {'label': '优秀', 'color': SUCCESS_COLOR, 'background': '#EDF9F6', 'border': '#BDE4DA'}
    if ratio <= 1.0:
        return {'label': '良好', 'color': INFO_COLOR, 'background': '#EEF6FB', 'border': '#B8D7E6'}
    if ratio <= 1.5:
        return {'label': '关注', 'color': WARN_COLOR, 'background': '#FFF7EA', 'border': '#F1D39C'}
    return {'label': '偏差较大', 'color': RISK_COLOR, 'background': '#FDF0EE', 'border': '#F2C5BE'}


def grade_from_level_diff(level_diff: Optional[int], tolerance: int = 2) -> Dict[str, str]:
    if level_diff is None:
        return {'label': '待比对', 'color': NEUTRAL_COLOR, 'background': '#F3F6F5', 'border': '#D9E1DF'}
    if level_diff == 0:
        return {'label': '精确命中', 'color': SUCCESS_COLOR, 'background': '#EAF7F1', 'border': '#AADBC9'}
    if level_diff <= tolerance:
        return {'label': '达标', 'color': INFO_COLOR, 'background': '#EEF3FA', 'border': '#BFD0EA'}
    return {'label': '偏差', 'color': RISK_COLOR, 'background': '#FCEFEB', 'border': '#EDC8C1'}


class PredictionEngine:
    def __init__(self, root: Path):
        self.root = root
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        classification_dir = self.root / 'saved_models' / 'final_cnn1d_classification_ensemble_grade_tol3'
        preferred_dir = self.root / 'saved_models' / 'final_cnn1d_weighted_l1_ensemble'
        fallback_dir = self.root / 'saved_models' / 'final_cnn1d_ensemble'
        if classification_dir.exists():
            self.saved_model_dir = classification_dir
        else:
            self.saved_model_dir = preferred_dir if preferred_dir.exists() else fallback_dir
        self.metadata = json.loads((self.saved_model_dir / 'model_metadata.json').read_text(encoding='utf-8'))
        self.is_classifier = str(self.metadata.get('model_type', '')).endswith('classifier_ensemble')
        final_config_path = self.root / 'results' / 'final_summary' / 'final_cnn1d_config.json'
        self.final_config = json.loads(final_config_path.read_text(encoding='utf-8')) if final_config_path.exists() else {}
        self.wavelengths = pd.read_csv(self.root / 'processed' / 'wavelengths_200_800.csv')['wavelength_nm'].to_numpy(dtype=np.float32)
        comparison_path = self.root / 'results' / 'final_summary' / 'model_comparison_table.csv'
        target_metric_path = self.root / 'results' / 'final_summary' / 'final_cnn1d_target_metrics.csv'
        self.comparison_df = pd.read_csv(comparison_path) if comparison_path.exists() else pd.DataFrame()
        self.target_metric_df = pd.read_csv(target_metric_path) if target_metric_path.exists() else pd.DataFrame()
        self.label_map = self._load_label_map()
        self.label_schema = load_label_schema(self.root / 'processed' / 'label_mapping.csv') if self.is_classifier else None
        stats = self._load_standardization_stats()
        self.x_mean, self.x_std = stats[0], stats[1]
        self.y_mean, self.y_std = (None, None) if self.is_classifier else (stats[2], stats[3])
        self.models = self._load_models()
        self.recommended_mode_label = f"{self.get_recommended_backend_name()} (推荐)"
        self.mode_labels = [self.recommended_mode_label] + [f'CNN1D Seed {seed}' for seed in self.metadata['seeds']]
        self.target_metric_map = self._build_target_metric_map()

    def _load_label_map(self) -> Dict[str, float]:
        mapping_df = pd.read_csv(self.root / 'processed' / 'label_mapping.csv')
        return dict(zip(mapping_df['code'].astype(str), mapping_df['value'].astype(float)))

    def _load_standardization_stats(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.is_classifier:
            first_seed = self.metadata['seeds'][0]
            stats_path = self.saved_model_dir / f'seed_{first_seed}' / 'standardization_stats.npz'
            stats = np.load(stats_path)
            empty = np.zeros((1, 3), dtype=np.float32)
            return stats['x_mean'].astype(np.float32), stats['x_std'].astype(np.float32), empty, empty
        data_npz = np.load(self.root / 'processed' / 'water_quality_200_800.npz', allow_pickle=True)
        split_df = pd.read_csv(self.root / 'processed' / 'splits' / 'split_seed42.csv')
        train_names = split_df.loc[split_df['split'] == 'train', 'sample_name'].astype(str).tolist()
        name_to_index = {str(name): idx for idx, name in enumerate(data_npz['sample_names'])}
        indices = [name_to_index[name] for name in train_names]
        X_train = data_npz['X'][indices].astype(np.float32)
        y_train = np.stack([
            data_npz['cod'][indices],
            data_npz['no3'][indices],
            data_npz['turbidity'][indices],
        ], axis=1).astype(np.float32)
        x_mean = X_train.mean(axis=0, keepdims=True)
        x_std = X_train.std(axis=0, keepdims=True)
        x_std[x_std < 1e-6] = 1.0
        y_mean = y_train.mean(axis=0, keepdims=True)
        y_std = y_train.std(axis=0, keepdims=True)
        y_std[y_std < 1e-6] = 1.0
        return x_mean, x_std, y_mean, y_std

    def _load_models(self) -> Dict[str, torch.nn.Module]:
        model_config = self.metadata['model_config']
        models: Dict[str, torch.nn.Module] = {}
        for seed in self.metadata['seeds']:
            if self.is_classifier:
                model = build_classifier(
                    input_length=len(self.wavelengths),
                    model_config=model_config,
                    schema=self.label_schema,
                ).to(self.device)
                state_path = self.saved_model_dir / f'seed_{seed}' / 'cnn1d_classifier_best.pt'
            else:
                model = build_model('cnn1d', input_length=len(self.wavelengths), model_config=model_config).to(self.device)
                state_path = self.saved_model_dir / f'seed_{seed}' / 'cnn1d_best.pt'
            state_dict = torch.load(state_path, map_location=self.device, weights_only=True)
            model.load_state_dict(state_dict)
            model.eval()
            models[f'seed_{seed}'] = model
        return models

    def available_modes(self) -> List[str]:
        return self.mode_labels

    def _build_target_metric_map(self) -> Dict[str, Dict[str, float]]:
        rows: Dict[str, Dict[str, float]] = {}
        if self.target_metric_df.empty:
            return rows
        for _, row in self.target_metric_df.iterrows():
            target_key = str(row['target'])
            rows[target_key] = {
                'rmse_mean': float(row['rmse_mean']),
                'mae_mean': float(row['mae_mean']),
                'r2_mean': float(row['r2_mean']),
            }
        return rows

    def get_target_metric(self, target_name: str) -> Optional[Dict[str, float]]:
        target_key = TARGET_METRIC_NAME_MAP.get(target_name)
        if target_key is None:
            return None
        return self.target_metric_map.get(target_key)

    def get_best_overall_model_name(self) -> str:
        if self.comparison_df.empty:
            return self.get_recommended_backend_name()
        best_row = self.comparison_df.sort_values('test_rmse_mean', ascending=True).iloc[0]
        return str(best_row['model'])

    def get_best_traditional_model_name(self) -> str:
        if self.comparison_df.empty:
            return 'N/A'
        traditional_df = self.comparison_df[self.comparison_df['model'].isin(['PLSR', 'SVR'])]
        best_row = traditional_df.sort_values('test_rmse_mean', ascending=True).iloc[0]
        return str(best_row['model'])

    def get_best_deep_model_name(self) -> str:
        if self.comparison_df.empty:
            return self.get_recommended_backend_name()
        deep_df = self.comparison_df[self.comparison_df['model'].isin(['CNN1D', 'CNN1D+Attention'])]
        best_row = deep_df.sort_values('test_rmse_mean', ascending=True).iloc[0]
        return str(best_row['model'])

    def get_recommended_backend_name(self) -> str:
        return str(self.metadata.get('display_name', self.saved_model_dir.name))

    def get_training_strategy_text(self) -> str:
        if self.is_classifier:
            weights = self.metadata.get('training_config_template', {}).get('target_weights', [1, 1, 1])
            weights_text = ', '.join(f'{float(value):g}' for value in weights)
            return f'三头分类 CrossEntropy + 多目标权重 [{weights_text}]'
        training_config = self.metadata.get('training_config_template', {})
        loss_name = str(training_config.get('loss_name', 'mse')).upper()
        target_weights = training_config.get('target_weights')
        if target_weights:
            weights_text = ', '.join(f'{float(value):g}' for value in target_weights)
            return f'{loss_name} 损失 + 多目标加权 [{weights_text}]'
        return f'{loss_name} 损失'

    def get_final_cnn1d_metric_text(self) -> str:
        if self.is_classifier:
            tolerance_path = self.root / 'results' / 'classification_final_grade_tol3' / 'grade_tolerance_accuracy.csv'
            if tolerance_path.exists():
                tolerance_df = pd.read_csv(tolerance_path)
                row = tolerance_df.loc[tolerance_df['grade_tolerance'] == 2]
                if not row.empty:
                    mean_acc = float(row.iloc[0]['mean_accuracy']) * 100
                    return f'测试集三参数平均准确率={mean_acc:.2f}%（等级误差≤2）'
            metrics = self.metadata.get('ensemble_metrics', {}).get('test', {}).get('aggregate', {})
            mean_acc = float(metrics.get('mean_accuracy', 0.0)) * 100
            return f'测试集三参数平均等级准确率={mean_acc:.2f}%'
        cnn_row = self.comparison_df.loc[self.comparison_df['model'] == 'CNN1D'].iloc[0]
        return (
            f"测试集平均 R²={float(cnn_row['test_r2_mean']):.4f}，"
            f"RMSE={float(cnn_row['test_rmse_mean']):.4f}"
        )

    def get_result_basis_text(self) -> str:
        result_basis = str(self.final_config.get('result_basis', self.metadata.get('result_basis', '')))
        if result_basis == 'weighted_l1_target_weight_5seed_mean':
            return 'Weighted-L1 + target-weight 5-seed mean'
        return result_basis

    def _mode_key_to_models(self, mode_label: str) -> List[torch.nn.Module]:
        if mode_label == self.recommended_mode_label or 'Ensemble' in mode_label:
            return list(self.models.values())
        seed = mode_label.split()[-1]
        return [self.models[f'seed_{seed}']]

    def _read_spectrum(self, file_path: Path) -> Dict[str, object]:
        df = pd.read_excel(file_path)
        if df.shape[1] < 2:
            raise ValueError('输入文件至少需要包含两列：波长和吸光度。')

        wave = pd.to_numeric(df.iloc[:, 0], errors='coerce').to_numpy(dtype=np.float64)
        absorb = pd.to_numeric(df.iloc[:, 1], errors='coerce').to_numpy(dtype=np.float64)
        valid = ~(np.isnan(wave) | np.isnan(absorb))
        wave = wave[valid]
        absorb = absorb[valid]
        if wave.size == 0:
            raise ValueError('输入文件没有可用的数值光谱数据。')

        order = np.argsort(wave)
        wave = wave[order]
        absorb = absorb[order]

        mask = (wave >= 200.0) & (wave <= 800.0)
        trimmed_wave = wave[mask]
        trimmed_absorb = absorb[mask]
        if trimmed_wave.size < 10:
            raise ValueError('输入文件在 200-800 nm 范围内的数据点不足。')

        interpolated = (len(trimmed_wave) != len(self.wavelengths)) or (not np.allclose(trimmed_wave, self.wavelengths, atol=1e-3))
        model_input = np.interp(self.wavelengths, trimmed_wave, trimmed_absorb).astype(np.float32)
        return {
            'raw_wave': wave,
            'raw_absorb': absorb,
            'trimmed_wave': trimmed_wave,
            'trimmed_absorb': trimmed_absorb,
            'model_input': model_input,
            'interpolated': interpolated,
            'valid_points': int(trimmed_wave.size),
        }

    def _parse_actuals(self, filename: str) -> Optional[Dict[str, float]]:
        match = FILENAME_PATTERN.match(filename)
        if not match:
            return None
        codes = {
            'COD': f"A{int(match.group('a'))}",
            'NO3': f"B{int(match.group('b'))}",
            '浊度': f"D{int(match.group('d'))}",
        }
        actuals: Dict[str, float] = {}
        for target, code in codes.items():
            value = self.label_map.get(code)
            if value is None:
                return None
            actuals[target] = float(value)
        return actuals

    def _parse_actual_codes(self, filename: str) -> Optional[Dict[str, str]]:
        match = FILENAME_PATTERN.match(filename)
        if not match:
            return None
        return {
            'COD': f"A{int(match.group('a'))}",
            'NO3': f"B{int(match.group('b'))}",
            '浊度': f"D{int(match.group('d'))}",
        }

    def _class_index_to_prediction(self, target_name: str, class_index: int) -> Tuple[str, float]:
        schema_target = CLASSIFICATION_TARGET_NAME_MAP[target_name]
        code = self.label_schema['class_codes'][schema_target][int(class_index)]
        value = float(self.label_schema['class_values'][schema_target][int(class_index)])
        return code, value

    def predict_file(self, file_path: Path, mode_label: str) -> Dict[str, object]:
        spectrum = self._read_spectrum(file_path)
        x = ((spectrum['model_input'][None, :] - self.x_mean) / self.x_std).astype(np.float32)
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
                code, value = self._class_index_to_prediction(target, class_index)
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
            prediction_map = {'COD': float(pred[0]), 'NO3': float(pred[1]), '浊度': float(pred[2])}
        actual_map = self._parse_actuals(file_path.name)
        actual_codes = self._parse_actual_codes(file_path.name)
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
            'file_path': str(file_path),
            'file_name': file_path.name,
            'mode_label': mode_label,
            'predictions': prediction_map,
            'prediction_codes': prediction_codes,
            'prediction_confidence': confidence_map,
            'actuals': actual_map,
            'actual_codes': actual_codes,
            'errors': error_map,
            'exact_matches': exact_match_map,
            'grade_tolerances': grade_tolerance_map,
            **spectrum,
        }

    def predict_folder(
        self,
        folder: Path,
        mode_label: str,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        files = sorted(folder.glob('*.xlsx'))
        if not files:
            raise ValueError('所选文件夹中没有找到 xlsx 文件。')

        rows: List[Dict[str, object]] = []
        total = len(files)
        if progress_callback is not None:
            progress_callback(0, total, '准备开始批量预测...')
        for index, file_path in enumerate(files, start=1):
            result = self.predict_file(file_path, mode_label)
            row = {
                'sample_name': result['file_name'],
                'mode': mode_label,
                'pred_COD': result['predictions']['COD'],
                'pred_NO3': result['predictions']['NO3'],
                'pred_浊度': result['predictions']['浊度'],
            }
            if result.get('prediction_codes') is not None:
                row.update({
                    'pred_code_COD': result['prediction_codes']['COD'],
                    'pred_code_NO3': result['prediction_codes']['NO3'],
                    'pred_code_浊度': result['prediction_codes']['浊度'],
                    'confidence_COD': result['prediction_confidence']['COD'],
                    'confidence_NO3': result['prediction_confidence']['NO3'],
                    'confidence_浊度': result['prediction_confidence']['浊度'],
                })
            if result['actuals'] is not None:
                row.update(
                    {
                        'actual_COD': result['actuals']['COD'],
                        'actual_NO3': result['actuals']['NO3'],
                        'actual_浊度': result['actuals']['浊度'],
                        'abs_err_COD': result['errors']['COD'],
                        'abs_err_NO3': result['errors']['NO3'],
                        'abs_err_浊度': result['errors']['浊度'],
                    }
                )
                if result.get('actual_codes') is not None and result.get('exact_matches') is not None:
                    row.update({
                        'actual_code_COD': result['actual_codes']['COD'],
                        'actual_code_NO3': result['actual_codes']['NO3'],
                        'actual_code_浊度': result['actual_codes']['浊度'],
                        'exact_COD': result['exact_matches']['COD'],
                        'exact_NO3': result['exact_matches']['NO3'],
                        'exact_浊度': result['exact_matches']['浊度'],
                        'grade_diff_COD': result['grade_tolerances']['COD'],
                        'grade_diff_NO3': result['grade_tolerances']['NO3'],
                        'grade_diff_浊度': result['grade_tolerances']['浊度'],
                    })
            rows.append(row)
            if progress_callback is not None:
                progress_callback(index, total, file_path.name)

        results_df = pd.DataFrame(rows)
        summary_rows = []
        if {'abs_err_COD', 'abs_err_NO3', 'abs_err_浊度'}.issubset(results_df.columns):
            valid = results_df.dropna(subset=['abs_err_COD', 'abs_err_NO3', 'abs_err_浊度'])
            if not valid.empty:
                summary_rows.append({'metric': 'sample_count', 'value': len(results_df)})
                summary_rows.append({'metric': 'labeled_sample_count', 'value': len(valid)})
                summary_rows.append({'metric': 'MAE_COD', 'value': valid['abs_err_COD'].mean()})
                summary_rows.append({'metric': 'MAE_NO3', 'value': valid['abs_err_NO3'].mean()})
                summary_rows.append({'metric': 'MAE_浊度', 'value': valid['abs_err_浊度'].mean()})
        if not summary_rows:
            summary_rows.append({'metric': 'sample_count', 'value': len(results_df)})
            summary_rows.append({'metric': 'note', 'value': '文件名无法解析真实标签，未计算误差统计。'})
        summary_df = pd.DataFrame(summary_rows)
        return results_df, summary_df

    def export_batch_results(self, results_df: pd.DataFrame, summary_df: pd.DataFrame, output_path: Path) -> None:
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            results_df.to_excel(writer, sheet_name='predictions', index=False)
            summary_df.to_excel(writer, sheet_name='summary', index=False)


class WelcomePage(QWidget):
    def __init__(self, engine: PredictionEngine, enter_callback):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(32, 24, 32, 24)
        layout.setSpacing(18)

        hero = QFrame()
        hero.setStyleSheet(soft_gradient_card())
        apply_shadow(hero, blur=36, y_offset=10)
        hero_layout = QHBoxLayout(hero)
        hero_layout.setContentsMargins(28, 28, 28, 28)
        hero_layout.setSpacing(28)

        left_col = QVBoxLayout()
        left_col.setSpacing(14)
        badge = QLabel('Water Quality Intelligence Platform')
        badge.setStyleSheet(
            f'background: {ACCENT_COLOR}; color: {PRIMARY_DARK}; border-radius: 10px; padding: 7px 14px; font-weight: 800;'
        )
        badge.setMaximumWidth(210)
        title = QLabel('水质检测与结果判读平台')
        title.setStyleSheet(f'font-size: 34px; font-weight: 900; color: {TEXT_DARK}; letter-spacing: 0.5px;')
        subtitle = QLabel('面向 COD、NO3 与浊度的光谱检测、自动判级与批量结果输出')
        subtitle.setStyleSheet(f'font-size: 15px; color: {TEXT_MUTED};')
        subtitle.setWordWrap(True)
        intro = QLabel(
            '平台围绕样本接入、自动分析、结果判读和批量输出组织流程。'
            '页面默认展示关键检测结论、质量状态和可追溯的光谱信息，更接近实际交付场景。'
        )
        intro.setWordWrap(True)
        intro.setStyleSheet(f'font-size: 13px; color: {TEXT_DARK}; line-height: 1.7;')
        left_col.addWidget(badge)
        left_col.addWidget(title)
        left_col.addWidget(subtitle)
        left_col.addWidget(intro)

        status_row = QHBoxLayout()
        status_row.setSpacing(12)
        for label, value in [
            ('当前分析引擎', engine.get_recommended_backend_name()),
            ('运行策略', engine.get_training_strategy_text()),
            ('计算设备', str(engine.device)),
            ('分析波段', '200-800 nm'),
        ]:
            box = QFrame()
            box.setStyleSheet(
                'background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #FFFFFF, stop:1 #F4FBF9);'
                'border-radius: 16px; border: 1px solid #DCE9E5;'
            )
            box_layout = QVBoxLayout(box)
            box_layout.setContentsMargins(16, 12, 16, 12)
            box_layout.setSpacing(6)
            key = QLabel(label)
            key.setStyleSheet(f'color: {TEXT_MUTED}; font-size: 12px;')
            val = QLabel(value)
            val.setStyleSheet(f'color: {TEXT_DARK}; font-size: 14px; font-weight: 700;')
            val.setWordWrap(True)
            box_layout.addWidget(key)
            box_layout.addWidget(val)
            status_row.addWidget(box)
        left_col.addLayout(status_row)

        highlights = QFrame()
        highlights.setStyleSheet(
            'background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #FFFFFF, stop:1 #F8FCFB);'
            'border-radius: 18px; border: 1px solid #DDE8E5;'
        )
        highlights_layout = QVBoxLayout(highlights)
        highlights_layout.setContentsMargins(22, 20, 22, 20)
        highlights_layout.setSpacing(12)
        highlights_title = QLabel('运行概况')
        highlights_title.setStyleSheet(f'font-size: 15px; font-weight: 700; color: {TEXT_DARK};')
        highlights_text = QTextEdit()
        highlights_text.setReadOnly(True)
        highlights_text.setStyleSheet(f'background: transparent; border: none; color: {TEXT_DARK}; font-size: 13px;')
        highlights_text.setPlainText(
            f'1. 主分析引擎：{engine.get_recommended_backend_name()}\n'
            f'2. 备用对比模型：{engine.get_best_traditional_model_name()}\n'
            f'3. 当前质量指标：{engine.get_final_cnn1d_metric_text()}\n'
            f'4. 输出口径：{engine.get_result_basis_text()}'
        )
        highlights_layout.addWidget(highlights_title)
        highlights_layout.addWidget(highlights_text)
        left_col.addWidget(highlights)

        cta_row = QHBoxLayout()
        cta_row.setSpacing(12)
        enter_btn = QPushButton('进入工作台')
        enter_btn.setCursor(Qt.PointingHandCursor)
        enter_btn.setStyleSheet(button_style('primary'))
        enter_btn.clicked.connect(enter_callback)
        quick_note = QLabel('支持检测受理、结果复核与批量导出')
        quick_note.setStyleSheet(
            f'background: #FFF7E8; color: {WARN_COLOR}; border: 1px solid #F0D39F; '
            'border-radius: 10px; padding: 8px 12px; font-size: 12px; font-weight: 700;'
        )
        cta_row.addWidget(enter_btn, 0)
        cta_row.addWidget(quick_note, 0, Qt.AlignVCenter)
        cta_row.addStretch(1)
        left_col.addLayout(cta_row)

        hero_layout.addLayout(left_col, 1)

        right_col = QVBoxLayout()
        right_col.setSpacing(14)

        right_intro = QFrame()
        right_intro.setStyleSheet(
            f'background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {PRIMARY_COLOR}, stop:1 {PRIMARY_DARK});'
            'border-radius: 22px; border: 1px solid rgba(255,255,255,0.12);'
        )
        intro_layout = QVBoxLayout(right_intro)
        intro_layout.setContentsMargins(24, 24, 24, 24)
        intro_layout.setSpacing(10)
        intro_kicker = QLabel('业务工作台')
        intro_kicker.setStyleSheet('color: rgba(255,255,255,0.76); font-size: 12px; font-weight: 700;')
        intro_title = QLabel('围绕检测流转和结果交付组织界面，而不是围绕课题展示组织界面')
        intro_title.setWordWrap(True)
        intro_title.setStyleSheet('color: white; font-size: 20px; font-weight: 800; line-height: 1.5;')
        intro_desc = QLabel('单样本分析、光谱复核、批量任务和质量监控统一到同一套操作框架中。')
        intro_desc.setWordWrap(True)
        intro_desc.setStyleSheet('color: rgba(255,255,255,0.82); font-size: 12px;')
        intro_layout.addWidget(intro_kicker)
        intro_layout.addWidget(intro_title)
        intro_layout.addWidget(intro_desc)
        right_col.addWidget(right_intro)

        for heading, body, tint in [
            ('检测结论', '统一呈现判级结果、浓度映射、状态标签与置信度，便于直接出具检测判断。', '#F3FBF9'),
            ('批量任务', '支持目录级自动处理和 Excel 结果交付，适合连续样本或日常送检场景。', '#FFF8F2'),
            ('光谱复核', '保留原始曲线和有效波段视图，便于异常样本复核与过程追溯。', '#F5F7FE'),
        ]:
            feature = QFrame()
            feature.setStyleSheet(
                f'background: {tint}; border-radius: 18px; border: 1px solid #DDE7E4;'
            )
            feature_layout = QVBoxLayout(feature)
            feature_layout.setContentsMargins(18, 16, 18, 16)
            feature_layout.setSpacing(6)
            feature_heading = QLabel(heading)
            feature_heading.setStyleSheet(f'font-size: 14px; font-weight: 800; color: {TEXT_DARK};')
            feature_body = QLabel(body)
            feature_body.setWordWrap(True)
            feature_body.setStyleSheet(f'font-size: 12px; color: {TEXT_MUTED};')
            feature_layout.addWidget(feature_heading)
            feature_layout.addWidget(feature_body)
            right_col.addWidget(feature)

        right_col.addStretch(1)
        hero_layout.addLayout(right_col, 0)

        layout.addWidget(hero)
        layout.addStretch(1)


class SinglePredictionTab(QWidget):
    def __init__(self, engine: PredictionEngine, spectrum_callback: Optional[Callable[[Dict[str, object]], None]] = None):
        super().__init__()
        self.engine = engine
        self.spectrum_callback = spectrum_callback
        self.current_result: Optional[Dict[str, object]] = None
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(12)

        controls = QFrame()
        controls.setStyleSheet(panel_style('#D7E5E1', '#FBFEFD'))
        apply_shadow(controls, blur=22, y_offset=6)
        controls_layout = QGridLayout(controls)
        controls_layout.setContentsMargins(20, 18, 20, 18)
        controls_layout.setHorizontalSpacing(12)
        controls_layout.setVerticalSpacing(12)

        section_title = QLabel('单样本检测受理')
        section_title.setStyleSheet(f'font-size: 16px; font-weight: 800; color: {TEXT_DARK};')
        section_desc = QLabel('导入单个光谱样本后，系统将完成自动判级、置信度评估和结果摘要生成。')
        section_desc.setStyleSheet(f'font-size: 12px; color: {TEXT_MUTED};')
        controls_layout.addWidget(section_title, 0, 0, 1, 3)
        controls_layout.addWidget(section_desc, 1, 0, 1, 3)

        self.file_edit = QLineEdit()
        self.file_edit.setPlaceholderText('请选择待检测的 xlsx 光谱文件')
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(self.engine.available_modes())
        select_btn = QPushButton('选择文件')
        predict_btn = QPushButton('执行检测')
        select_btn.setCursor(Qt.PointingHandCursor)
        predict_btn.setCursor(Qt.PointingHandCursor)
        select_btn.setStyleSheet(button_style('ghost'))
        predict_btn.setStyleSheet(button_style('primary'))
        select_btn.clicked.connect(self.choose_file)
        predict_btn.clicked.connect(self.run_prediction)

        controls_layout.addWidget(QLabel('样本文件'), 2, 0)
        controls_layout.addWidget(self.file_edit, 2, 1)
        controls_layout.addWidget(select_btn, 2, 2)
        controls_layout.addWidget(QLabel('分析模式'), 3, 0)
        controls_layout.addWidget(self.mode_combo, 3, 1)
        controls_layout.addWidget(predict_btn, 3, 2)

        self.info_label = QLabel('等待接收样本。')
        self.info_label.setStyleSheet(f'color: {TEXT_MUTED}; font-size: 12px;')
        controls_layout.addWidget(self.info_label, 4, 0, 1, 3)

        workflow_row = QHBoxLayout()
        workflow_row.setSpacing(10)
        workflow_row.addWidget(build_info_block('1. 样本接入', '选择待检测光谱文件，系统校验格式与有效波段。'))
        workflow_row.addWidget(build_info_block('2. 自动分析', '调用当前分析引擎输出三项指标的检测等级与置信度。', '#FFF8F2'))
        workflow_row.addWidget(build_info_block('3. 结果判读', '根据等级偏差和浓度映射生成可直接复核的结论卡片。', '#F5F7FE'))
        root_layout.addWidget(controls)
        root_layout.addLayout(workflow_row)

        result_group = QGroupBox('检测结果')
        result_group.setStyleSheet(f'QGroupBox {{font-weight: 700; color: {TEXT_DARK};}}')
        result_layout = QGridLayout(result_group)
        result_layout.setHorizontalSpacing(14)
        self.result_labels: Dict[str, QLabel] = {}
        self.result_cards: Dict[str, QFrame] = {}
        self.result_badges: Dict[str, QLabel] = {}
        for idx, name in enumerate(TARGET_KEYS):
            pred = QLabel('--')
            actual = QLabel('--')
            error = QLabel('--')
            confidence = QLabel('--')
            badge = QLabel('待比对')
            pred.setStyleSheet(f'font-size: 22px; font-weight: 800; color: {PRIMARY_COLOR};')
            actual.setStyleSheet(f'color: {TEXT_DARK}; font-size: 13px;')
            error.setStyleSheet(f'color: {TEXT_MUTED}; font-size: 13px;')
            confidence.setStyleSheet(f'color: {TEXT_MUTED}; font-size: 13px;')
            badge.setAlignment(Qt.AlignCenter)
            badge.setStyleSheet(
                f'background: #F3F6F5; color: {NEUTRAL_COLOR}; border-radius: 8px; padding: 5px 10px; font-weight: 700;'
            )
            card = QFrame()
            card.setStyleSheet(card_style('#E3EFED'))
            apply_shadow(card, blur=18, y_offset=4)
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(18, 18, 18, 18)
            card_layout.setSpacing(9)
            top_row = QHBoxLayout()
            title = QLabel(name)
            title.setStyleSheet(f'font-size: 15px; font-weight: 800; color: {TEXT_DARK};')
            top_row.addWidget(title)
            top_row.addStretch(1)
            top_row.addWidget(badge)
            card_layout.addLayout(top_row)
            card_layout.addWidget(pred)
            label_actual = QLabel('参考等级 / 浓度')
            label_error = QLabel('偏差情况')
            label_confidence = QLabel('结果置信度')
            for small_label in [label_actual, label_error, label_confidence]:
                small_label.setStyleSheet(f'color: {TEXT_MUTED}; font-size: 12px; font-weight: 600;')
            card_layout.addWidget(label_confidence)
            card_layout.addWidget(confidence)
            card_layout.addWidget(label_actual)
            card_layout.addWidget(actual)
            card_layout.addWidget(label_error)
            card_layout.addWidget(error)
            result_layout.addWidget(card, 0, idx)
            self.result_labels[f'{name}_pred'] = pred
            self.result_labels[f'{name}_actual'] = actual
            self.result_labels[f'{name}_error'] = error
            self.result_labels[f'{name}_confidence'] = confidence
            self.result_cards[name] = card
            self.result_badges[name] = badge
        root_layout.addWidget(result_group)
        root_layout.addStretch(1)

    def choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, '选择光谱文件', str(ROOT), 'Excel Files (*.xlsx)')
        if path:
            self.file_edit.setText(path)

    def run_prediction(self) -> None:
        file_path = self.file_edit.text().strip()
        if not file_path:
            QMessageBox.warning(self, '提示', '请先选择一个待检测的 xlsx 文件。')
            return
        try:
            result = self.engine.predict_file(Path(file_path), self.mode_combo.currentText())
        except Exception as exc:
            QMessageBox.critical(self, '检测失败', str(exc))
            return
        self.current_result = result
        self.update_result_view(result)
        if self.spectrum_callback is not None:
            self.spectrum_callback(result)

    def update_result_view(self, result: Dict[str, object]) -> None:
        for target in TARGET_KEYS:
            pred_code = None if result.get('prediction_codes') is None else result['prediction_codes'].get(target)
            confidence = None if result.get('prediction_confidence') is None else result['prediction_confidence'].get(target)
            if pred_code is not None:
                self.result_labels[f'{target}_pred'].setText(f"{pred_code} · {result['predictions'][target]:g}")
                self.result_labels[f'{target}_confidence'].setText('--' if confidence is None else f'{confidence * 100:.2f}%')
            else:
                self.result_labels[f'{target}_pred'].setText(f"{result['predictions'][target]:.4f}")
                self.result_labels[f'{target}_confidence'].setText('--')
            if result['actuals'] is not None:
                actual_code = None if result.get('actual_codes') is None else result['actual_codes'].get(target)
                if actual_code is not None:
                    self.result_labels[f'{target}_actual'].setText(f"{actual_code} · {result['actuals'][target]:g}")
                    level_diff = result['grade_tolerances'][target]
                    self.result_labels[f'{target}_error'].setText(
                        f"等级差 {level_diff} | 浓度偏差 {result['errors'][target]:.4g}"
                    )
                    status = grade_from_level_diff(level_diff)
                else:
                    self.result_labels[f'{target}_actual'].setText(f"{result['actuals'][target]:.4f}")
                    self.result_labels[f'{target}_error'].setText(f"{result['errors'][target]:.4f}")
                    metric = self.engine.get_target_metric(target)
                    status = grade_from_error(result['errors'][target], None if metric is None else metric['rmse_mean'])
            else:
                self.result_labels[f'{target}_actual'].setText('无法解析')
                self.result_labels[f'{target}_error'].setText('--')
                status = grade_from_error(None, None)
            self.result_cards[target].setStyleSheet(card_style(status['border'], status['background']))
            self.result_badges[target].setText(status['label'])
            self.result_badges[target].setStyleSheet(
                f"background: {status['background']}; color: {status['color']}; border-radius: 6px; "
                f"padding: 4px 10px; font-weight: 700; border: 1px solid {status['border']};"
            )
            self.result_labels[f'{target}_pred'].setStyleSheet(
                f"font-size: 22px; font-weight: 800; color: {status['color']};"
            )
        interp_text = '已完成波长对齐' if result['interpolated'] else '波长轴已匹配'
        self.info_label.setText(
            f"样本：{result['file_name']} | 有效点数：{result['valid_points']} | {interp_text} | 模式：{result['mode_label']} | 详细曲线请查看“光谱复核”页"
        )


class BatchPredictionTab(QWidget):
    def __init__(self, engine: PredictionEngine):
        super().__init__()
        self.engine = engine
        self.results_df = pd.DataFrame()
        self.summary_df = pd.DataFrame()

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(12)

        controls = QFrame()
        controls.setStyleSheet(panel_style('#D7E5E1', '#FBFEFD'))
        apply_shadow(controls, blur=22, y_offset=6)
        controls_layout = QGridLayout(controls)
        controls_layout.setContentsMargins(20, 18, 20, 18)

        section_title = QLabel('批量检测任务')
        section_title.setStyleSheet(f'font-size: 16px; font-weight: 800; color: {TEXT_DARK};')
        section_desc = QLabel('针对文件夹内样本执行连续检测，输出任务进度、批量结果和交付文件。')
        section_desc.setStyleSheet(f'font-size: 12px; color: {TEXT_MUTED};')
        controls_layout.addWidget(section_title, 0, 0, 1, 4)
        controls_layout.addWidget(section_desc, 1, 0, 1, 4)

        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText('请选择包含待检测样本的目录')
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(self.engine.available_modes())
        self.folder_btn = QPushButton('选择文件夹')
        self.run_btn = QPushButton('启动任务')
        self.export_btn = QPushButton('导出报表')
        self.folder_btn.setCursor(Qt.PointingHandCursor)
        self.run_btn.setCursor(Qt.PointingHandCursor)
        self.export_btn.setCursor(Qt.PointingHandCursor)
        self.folder_btn.setStyleSheet(button_style('ghost'))
        self.run_btn.setStyleSheet(button_style('primary'))
        self.export_btn.setStyleSheet(button_style('secondary'))
        self.folder_btn.clicked.connect(self.choose_folder)
        self.run_btn.clicked.connect(self.run_batch)
        self.export_btn.clicked.connect(self.export_results)

        controls_layout.addWidget(QLabel('任务目录'), 2, 0)
        controls_layout.addWidget(self.folder_edit, 2, 1)
        controls_layout.addWidget(self.folder_btn, 2, 2)
        controls_layout.addWidget(QLabel('分析模式'), 3, 0)
        controls_layout.addWidget(self.mode_combo, 3, 1)
        controls_layout.addWidget(self.run_btn, 3, 2)
        controls_layout.addWidget(self.export_btn, 3, 3)

        self.summary_label = QLabel('等待创建批量任务。')
        self.summary_label.setStyleSheet(f'color: {TEXT_MUTED}; font-size: 12px;')
        controls_layout.addWidget(self.summary_label, 4, 0, 1, 4)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat('等待启动')
        controls_layout.addWidget(self.progress_bar, 5, 0, 1, 4)

        task_row = QHBoxLayout()
        task_row.setSpacing(10)
        task_row.addWidget(build_info_block('任务准备', '系统将扫描任务目录中的 Excel 光谱文件并进行格式校验。'))
        task_row.addWidget(build_info_block('批量分析', '逐个样本完成判级输出，同时实时刷新任务进度。', '#FFF8F2'))
        task_row.addWidget(build_info_block('结果交付', '生成表格报表，便于归档、复核与外部传递。', '#F5F7FE'))

        splitter = QSplitter(Qt.Vertical)
        self.table_model = DataFrameModel(pd.DataFrame())
        table = QTableView()
        table.setModel(self.table_model)
        table.setAlternatingRowColors(True)
        table.horizontalHeader().setStretchLastSection(True)

        self.batch_plot = PlotCanvas(width=7.5, height=4.5)
        splitter.addWidget(table)
        splitter.addWidget(self.batch_plot)
        splitter.setSizes([420, 260])

        root_layout.addWidget(controls)
        root_layout.addLayout(task_row)
        root_layout.addWidget(splitter, 1)

    def choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, '选择文件夹', str(ROOT))
        if folder:
            self.folder_edit.setText(folder)

    def run_batch(self) -> None:
        folder = self.folder_edit.text().strip()
        if not folder:
            QMessageBox.warning(self, '提示', '请先选择包含样本的任务目录。')
            return
        self._set_running_state(True)
        try:
            self.results_df, self.summary_df = self.engine.predict_folder(
                Path(folder),
                self.mode_combo.currentText(),
                progress_callback=self._on_progress,
            )
        except Exception as exc:
            self._set_running_state(False)
            QMessageBox.critical(self, '批量任务失败', str(exc))
            return
        self._set_running_state(False)
        self.table_model.set_frame(self.results_df)
        self._update_summary_text()
        self._draw_batch_plot()
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat(f'任务完成，共处理 {len(self.results_df)} 个文件')

    def export_results(self) -> None:
        if self.results_df.empty:
            QMessageBox.information(self, '提示', '请先执行批量检测任务。')
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            '导出检测报表',
            str(ROOT / 'batch_prediction_results_uvvis.xlsx'),
            'Excel Files (*.xlsx)'
        )
        if not path:
            return
        try:
            self.engine.export_batch_results(self.results_df, self.summary_df, Path(path))
        except Exception as exc:
            QMessageBox.critical(self, '导出失败', str(exc))
            return
        QMessageBox.information(self, '完成', f'检测报表已导出到：\n{path}')

    def _set_running_state(self, running: bool) -> None:
        self.folder_btn.setEnabled(not running)
        self.run_btn.setEnabled(not running)
        self.export_btn.setEnabled(not running)
        self.mode_combo.setEnabled(not running)
        if running:
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat('正在准备批量任务...')

    def _on_progress(self, current: int, total: int, file_name: str) -> None:
        total = max(total, 1)
        percent = int(current * 100 / total)
        self.progress_bar.setValue(percent)
        if current == 0:
            self.progress_bar.setFormat(file_name)
        else:
            self.progress_bar.setFormat(f'任务处理中 {current}/{total}: {file_name}')
        QApplication.processEvents()

    def _update_summary_text(self) -> None:
        if {'grade_diff_COD', 'grade_diff_NO3', 'grade_diff_浊度'}.issubset(self.results_df.columns):
            valid = self.results_df.dropna(subset=['grade_diff_COD', 'grade_diff_NO3', 'grade_diff_浊度'])
            if not valid.empty:
                acc_cod = (valid['grade_diff_COD'] <= 2).mean() * 100
                acc_no3 = (valid['grade_diff_NO3'] <= 2).mean() * 100
                acc_turbidity = (valid['grade_diff_浊度'] <= 2).mean() * 100
                mean_acc = np.mean([acc_cod, acc_no3, acc_turbidity])
                self.summary_label.setText(
                    f"任务样本数：{len(self.results_df)} | 可复核样本：{len(valid)} | "
                    f"等级误差≤2 平均达标率={mean_acc:.2f}% | "
                    f"COD={acc_cod:.2f}% | NO3={acc_no3:.2f}% | 浊度={acc_turbidity:.2f}%"
                )
                return
        if 'abs_err_COD' in self.results_df.columns:
            valid = self.results_df.dropna(subset=['abs_err_COD', 'abs_err_NO3', 'abs_err_浊度'])
            if not valid.empty:
                self.summary_label.setText(
                    f"任务样本数：{len(self.results_df)} | 可复核样本：{len(valid)} | "
                    f"MAE(COD)={valid['abs_err_COD'].mean():.4f} | "
                    f"MAE(NO3)={valid['abs_err_NO3'].mean():.4f} | "
                    f"MAE(浊度)={valid['abs_err_浊度'].mean():.4f}"
                )
                return
        self.summary_label.setText(f'任务样本数：{len(self.results_df)} | 当前文件名无法解析参考标签，未生成误差统计。')

    def _draw_batch_plot(self) -> None:
        self.batch_plot.figure.clear()
        has_grade_diff = {'grade_diff_COD', 'grade_diff_NO3', 'grade_diff_浊度'}.issubset(self.results_df.columns)
        if has_grade_diff and not self.results_df.dropna(subset=['grade_diff_COD', 'grade_diff_NO3', 'grade_diff_浊度']).empty:
            valid = self.results_df.dropna(subset=['grade_diff_COD', 'grade_diff_NO3', 'grade_diff_浊度'])
            targets = [('COD', 'grade_diff_COD'), ('NO3', 'grade_diff_NO3'), ('浊度', 'grade_diff_浊度')]
            for idx, (name, col) in enumerate(targets, start=1):
                ax = self.batch_plot.figure.add_subplot(1, 3, idx)
                counts = valid[col].value_counts().sort_index()
                ax.bar(counts.index.astype(str), counts.values, color=PRIMARY_COLOR, alpha=0.88)
                style_axis(ax, f'{name} 等级偏差分布', '等级差', '样本数')
            self.batch_plot.figure.tight_layout()
            self.batch_plot.draw_idle()
            return
        has_error = {'abs_err_COD', 'abs_err_NO3', 'abs_err_浊度'}.issubset(self.results_df.columns)
        if has_error and not self.results_df.dropna(subset=['abs_err_COD', 'abs_err_NO3', 'abs_err_浊度']).empty:
            valid = self.results_df.dropna(subset=['abs_err_COD', 'abs_err_NO3', 'abs_err_浊度'])
            targets = [('COD', 'abs_err_COD'), ('NO3', 'abs_err_NO3'), ('浊度', 'abs_err_浊度')]
            for idx, (name, col) in enumerate(targets, start=1):
                ax = self.batch_plot.figure.add_subplot(1, 3, idx)
                ax.hist(valid[col], bins=10, color=PRIMARY_COLOR, alpha=0.85)
                style_axis(ax, f'{name} 绝对偏差分布', '绝对误差', '样本数')
        else:
            ax = self.batch_plot.figure.add_subplot(111)
            ax.axis('off')
            ax.text(0.5, 0.5, '当前批量结果缺少可解析参考标签，\n无法生成偏差分布图。', ha='center', va='center', fontsize=12)
        self.batch_plot.figure.tight_layout()
        self.batch_plot.draw_idle()


class PerformanceTab(QWidget):
    def __init__(self, engine: PredictionEngine):
        super().__init__()
        self.engine = engine
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(12)

        if engine.is_classifier:
            tolerance_path = ROOT / 'results' / 'classification_final_grade_tol3' / 'grade_tolerance_accuracy.csv'
            self.comparison_df = pd.read_csv(tolerance_path)
            self.target_df = pd.read_csv(ROOT / 'results' / 'classification_final_grade_tol3' / 'cnn1d_classifier_seed_runs.csv')
            intro_text = (
                '本页用于查看当前检测引擎的质量监控信息，包括不同判级容差下的整体达标率与分参数表现。'
                '默认业务口径采用等级误差≤2。'
            )
        else:
            self.comparison_df = pd.read_csv(ROOT / 'results' / 'final_summary' / 'model_comparison_table.csv')
            self.target_df = pd.read_csv(ROOT / 'results' / 'final_summary' / 'final_cnn1d_target_metrics.csv')
            intro_text = (
                '本页用于查看模型质量对比与参数级表现，帮助确认当前生产使用的检测引擎是否处于预期水平。'
            )

        intro = QLabel(intro_text)
        intro.setStyleSheet(f'color: {TEXT_MUTED}; font-size: 13px;')
        root_layout.addWidget(intro)

        note = QLabel(
            f"当前引擎：{self.engine.get_recommended_backend_name()} | "
            f"运行策略：{self.engine.get_training_strategy_text()} | "
            f"关键指标：{self.engine.get_final_cnn1d_metric_text()}"
        )
        note.setWordWrap(True)
        note.setStyleSheet(f'color: {TEXT_DARK}; font-size: 12px;')
        root_layout.addWidget(note)

        monitor_row = QHBoxLayout()
        monitor_row.setSpacing(10)
        monitor_row.addWidget(build_info_block('质量监控', '观察整体达标率与关键指标波动，判断当前引擎是否稳定可用。'))
        monitor_row.addWidget(build_info_block('参数表现', '分别查看 COD、NO3、浊度的检测表现，定位薄弱参数。', '#FFF8F2'))
        monitor_row.addWidget(build_info_block('模型对比', '保留多模型或多配置对比结果，支持后续引擎切换决策。', '#F5F7FE'))
        root_layout.addLayout(monitor_row)

        self.table_model = DataFrameModel(self.comparison_df)
        self.target_model = DataFrameModel(self.target_df)

        split = QSplitter(Qt.Vertical)

        top = QWidget()
        top_layout = QHBoxLayout(top)
        table1 = QTableView()
        table1.setModel(self.table_model)
        table1.horizontalHeader().setStretchLastSection(True)
        table2 = QTableView()
        table2.setModel(self.target_model)
        table2.horizontalHeader().setStretchLastSection(True)
        top_layout.addWidget(table1)
        top_layout.addWidget(table2)

        bottom = QWidget()
        bottom_layout = QHBoxLayout(bottom)
        self.rmse_plot = PlotCanvas(width=5.0, height=3.6)
        self.r2_plot = PlotCanvas(width=5.0, height=3.6)
        bottom_layout.addWidget(self.rmse_plot)
        bottom_layout.addWidget(self.r2_plot)

        split.addWidget(top)
        split.addWidget(bottom)
        split.setSizes([320, 260])
        root_layout.addWidget(split, 1)

        self._draw_charts()

    def _draw_charts(self) -> None:
        if self.engine.is_classifier:
            colors = [PRIMARY_COLOR, SECONDARY_COLOR, '#D08B2C', '#7C8D8A']
            self.rmse_plot.figure.clear()
            ax1 = self.rmse_plot.figure.add_subplot(111)
            ax1.plot(
                self.comparison_df['grade_tolerance'],
                self.comparison_df['mean_accuracy'] * 100,
                marker='o',
                linewidth=2.2,
                color=PRIMARY_COLOR,
            )
            ax1.axhline(85, color=RISK_COLOR, linestyle='--', linewidth=1.2, alpha=0.8)
            style_axis(ax1, '整体达标率趋势', '允许等级误差', '准确率 (%)')
            ax1.set_ylim(55, 92)
            for _, row in self.comparison_df.iterrows():
                ax1.text(row['grade_tolerance'], row['mean_accuracy'] * 100 + 0.8, f"{row['mean_accuracy'] * 100:.1f}%", ha='center', fontsize=9)
            self.rmse_plot.figure.tight_layout()
            self.rmse_plot.draw_idle()

            self.r2_plot.figure.clear()
            ax2 = self.r2_plot.figure.add_subplot(111)
            row = self.comparison_df.loc[self.comparison_df['grade_tolerance'] == 2].iloc[0]
            names = ['COD', 'NO3', '浊度']
            values = [row['COD_accuracy'] * 100, row['NO3_accuracy'] * 100, row['Turbidity_accuracy'] * 100]
            bars = ax2.bar(names, values, color=colors[:3], width=0.58)
            style_axis(ax2, '等级误差≤2 分参数达标率', '参数', '准确率 (%)')
            ax2.set_ylim(0, 105)
            for bar in bars:
                height = float(bar.get_height())
                ax2.text(bar.get_x() + bar.get_width() / 2, height + 1.5, f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
            self.r2_plot.figure.tight_layout()
            self.r2_plot.draw_idle()
            return

        colors = ['#6FB1A5', '#0F6D6A', '#9BC1BC', '#D29F80']
        self.rmse_plot.figure.clear()
        ax1 = self.rmse_plot.figure.add_subplot(111)
        bars1 = ax1.bar(self.comparison_df['model'], self.comparison_df['test_rmse_mean'], color=colors, width=0.6)
        style_axis(ax1, '模型平均 RMSE', '模型', 'RMSE')
        ax1.tick_params(axis='x', rotation=12)
        for bar in bars1:
            height = float(bar.get_height())
            ax1.text(bar.get_x() + bar.get_width() / 2, height, f'{height:.2f}', ha='center', va='bottom', fontsize=9)
        self.rmse_plot.figure.tight_layout()
        self.rmse_plot.draw_idle()

        self.r2_plot.figure.clear()
        ax2 = self.r2_plot.figure.add_subplot(111)
        bars2 = ax2.bar(self.comparison_df['model'], self.comparison_df['test_r2_mean'], color=colors, width=0.6)
        style_axis(ax2, '模型平均 R²', '模型', 'R²')
        ax2.tick_params(axis='x', rotation=12)
        for bar in bars2:
            height = float(bar.get_height())
            ax2.text(bar.get_x() + bar.get_width() / 2, height, f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        self.r2_plot.figure.tight_layout()
        self.r2_plot.draw_idle()


class SpectrumTab(QWidget):
    def __init__(self):
        super().__init__()
        self.current_result: Optional[Dict[str, object]] = None

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(12)

        top_card = QFrame()
        top_card.setStyleSheet(panel_style('#D9E6E2', '#FBFEFD'))
        apply_shadow(top_card, blur=20, y_offset=5)
        top_layout = QVBoxLayout(top_card)
        top_layout.setContentsMargins(18, 16, 18, 16)
        title = QLabel('光谱复核')
        title.setStyleSheet(f'font-size: 18px; font-weight: 700; color: {TEXT_DARK};')
        desc = QLabel('展示原始输入曲线、有效分析波段及检测摘要，用于样本复核和异常排查。')
        desc.setWordWrap(True)
        desc.setStyleSheet(f'font-size: 12px; color: {TEXT_MUTED};')
        self.info_label = QLabel('等待样本分析结果。')
        self.info_label.setStyleSheet(f'font-size: 12px; color: {TEXT_MUTED};')
        top_layout.addWidget(title)
        top_layout.addWidget(desc)
        top_layout.addWidget(self.info_label)

        self.plot = PlotCanvas(width=8.8, height=5.8)

        root_layout.addWidget(top_card)
        root_layout.addWidget(self.plot, 1)

    def set_result(self, result: Dict[str, object]) -> None:
        self.current_result = result
        interp_text = '已完成波长对齐' if result['interpolated'] else '波长轴已匹配'
        self.info_label.setText(
            f"样本：{result['file_name']} | 模式：{result['mode_label']} | 有效点数：{result['valid_points']} | {interp_text}"
        )
        self._draw_plot(result)

    def _draw_plot(self, result: Dict[str, object]) -> None:
        self.plot.figure.clear()
        ax = self.plot.figure.add_subplot(111)
        ax.plot(
            result['raw_wave'],
            result['raw_absorb'],
            color='#ADCBC6',
            linewidth=1.0,
            alpha=0.65,
            label='原始曲线',
            zorder=1,
        )
        ax.axvspan(200, 800, color='#BEE7E2', alpha=0.28, label='有效分析波段 200-800 nm', zorder=0)
        ax.plot(
            result['trimmed_wave'],
            result['trimmed_absorb'],
            color=PRIMARY_COLOR,
            linewidth=1.55,
            label='分析区间曲线',
            zorder=2,
        )
        text_lines = [
            f"预测 COD: {result['prediction_codes']['COD']} · {result['predictions']['COD']:g}" if result.get('prediction_codes') else f"预测 COD: {result['predictions']['COD']:.3f}",
            f"预测 NO3: {result['prediction_codes']['NO3']} · {result['predictions']['NO3']:g}" if result.get('prediction_codes') else f"预测 NO3: {result['predictions']['NO3']:.3f}",
            f"预测 浊度: {result['prediction_codes']['浊度']} · {result['predictions']['浊度']:g}" if result.get('prediction_codes') else f"预测 浊度: {result['predictions']['浊度']:.3f}",
        ]
        if result['actuals'] is not None:
            if result.get('actual_codes'):
                text_lines += [
                    f"实际 COD: {result['actual_codes']['COD']} · {result['actuals']['COD']:g}",
                    f"实际 NO3: {result['actual_codes']['NO3']} · {result['actuals']['NO3']:g}",
                    f"实际 浊度: {result['actual_codes']['浊度']} · {result['actuals']['浊度']:g}",
                ]
            else:
                text_lines += [
                    f"实际 COD: {result['actuals']['COD']:.3f}",
                    f"实际 NO3: {result['actuals']['NO3']:.3f}",
                    f"实际 浊度: {result['actuals']['浊度']:.3f}",
                ]
        ax.text(
            0.018,
            0.98,
            '\n'.join(text_lines),
            transform=ax.transAxes,
            va='top',
            ha='left',
            fontsize=9,
            bbox=dict(boxstyle='round,pad=0.42', facecolor='white', alpha=0.92, edgecolor='#DCECEA'),
        )
        style_axis(ax, '样本光谱复核图', '波长 (nm)', '吸光度')
        ax.set_xlim(float(np.min(result['raw_wave'])), float(np.max(result['raw_wave'])))
        ax.legend(loc='upper right')
        self.plot.figure.tight_layout()
        self.plot.draw_idle()


class MainInterface(QWidget):
    def __init__(self, engine: PredictionEngine, back_callback):
        super().__init__()
        self.engine = engine
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(18, 18, 18, 18)
        root_layout.setSpacing(14)

        header = QFrame()
        header.setStyleSheet(
            'background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #FFFFFF, stop:0.65 #F6FBFA, stop:1 #FFF8F2);'
            'border-radius: 20px; border: 1px solid #D8E5E1;'
        )
        apply_shadow(header, blur=28, y_offset=8)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(20, 18, 20, 18)
        title_box = QVBoxLayout()
        title = QLabel('水质检测与结果判读平台')
        title.setStyleSheet(f'font-size: 22px; font-weight: 800; color: {TEXT_DARK};')
        detail = QLabel(
            f"当前引擎：{engine.get_recommended_backend_name()} | {engine.get_final_cnn1d_metric_text()} | 设备：{engine.device}"
        )
        detail.setStyleSheet(f'color: {TEXT_MUTED}; font-size: 12px;')
        title_box.addWidget(title)
        title_box.addWidget(detail)
        header_layout.addLayout(title_box)
        header_layout.addStretch(1)
        run_state = QLabel('运行状态正常')
        run_state.setStyleSheet(
            f'background: {ACCENT_COLOR}; color: {PRIMARY_DARK}; border: 1px solid #CDEAE3; '
            'border-radius: 10px; padding: 7px 12px; font-size: 12px; font-weight: 800;'
        )
        header_layout.addWidget(run_state)
        back_btn = QPushButton('返回首页')
        back_btn.setCursor(Qt.PointingHandCursor)
        back_btn.setStyleSheet(button_style('ghost'))
        back_btn.clicked.connect(back_callback)
        header_layout.addWidget(back_btn)

        self.spectrum_tab = SpectrumTab()
        tabs = QTabWidget()
        tabs.addTab(SinglePredictionTab(engine, self.spectrum_tab.set_result), '单样本检测')
        tabs.addTab(self.spectrum_tab, '光谱复核')
        tabs.addTab(BatchPredictionTab(engine), '批量任务')
        tabs.addTab(PerformanceTab(engine), '质量监控')

        root_layout.addWidget(header)
        root_layout.addWidget(tabs, 1)


class WaterQualityGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('水质检测与结果判读平台')
        self.resize(1380, 920)
        self.engine = PredictionEngine(ROOT)
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)

        self.welcome = WelcomePage(self.engine, self.enter_system)
        self.main_interface = MainInterface(self.engine, self.back_to_welcome)
        self.stack.addWidget(self.welcome)
        self.stack.addWidget(self.main_interface)
        self.stack.setCurrentWidget(self.welcome)

        self.setStyleSheet(
            f'''
            QMainWindow, QWidget {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {BG_COLOR}, stop:0.6 #F8FBFA, stop:1 #FFF8F1);
                color: {TEXT_DARK};
                font-family: "Microsoft YaHei UI";
            }}
            QLabel {{ color: {TEXT_DARK}; }}
            QLineEdit, QComboBox {{
                background: rgba(255, 255, 255, 0.96);
                border: 1px solid #CFDDD8;
                border-radius: 12px;
                padding: 9px 12px;
                min-height: 24px;
                selection-background-color: #CFEAE4;
            }}
            QLineEdit:focus, QComboBox:focus {{
                border: 1px solid {PRIMARY_COLOR};
                background: white;
            }}
            QPushButton {{
                background: rgba(255, 255, 255, 0.97);
                border: 1px solid #D1DEDA;
                border-radius: 12px;
                padding: 9px 16px;
                font-weight: 700;
                min-height: 24px;
            }}
            QPushButton:hover {{ border-color: {PRIMARY_COLOR}; color: {PRIMARY_COLOR}; background: #F8FCFB; }}
            QPushButton:pressed {{ background: #EAF4F2; }}
            QTabWidget::pane {{
                border: 1px solid #D8E3DF;
                border-radius: 18px;
                background: rgba(255, 255, 255, 0.94);
                top: -1px;
            }}
            QTabBar::tab {{
                background: #EEF5F3;
                padding: 11px 18px;
                margin-right: 6px;
                border: 1px solid #D8E2DF;
                border-bottom: none;
                border-top-left-radius: 12px;
                border-top-right-radius: 12px;
                font-weight: 800;
                color: {TEXT_MUTED};
            }}
            QTabBar::tab:selected {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {PRIMARY_COLOR}, stop:1 {SECONDARY_COLOR});
                color: white;
            }}
            QTableView {{
                background: white;
                border: 1px solid #D8E2DF;
                border-radius: 14px;
                gridline-color: #E6ECEA;
                alternate-background-color: #F8FAFA;
                selection-background-color: #DDEDEA;
                padding: 4px;
            }}
            QHeaderView::section {{
                background: #EEF5F3;
                padding: 8px;
                border: none;
                border-bottom: 1px solid #D8E2DF;
                font-weight: 800;
            }}
            QGroupBox {{
                border: 1px solid #D8E2DF;
                border-radius: 18px;
                margin-top: 14px;
                background: rgba(255, 255, 255, 0.96);
                font-weight: 800;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 14px;
                padding: 2px 8px;
                color: {PRIMARY_DARK};
                background: #F3FAF8;
                border-radius: 8px;
            }}
            QTextEdit {{ border: none; }}
            QProgressBar {{
                background: white;
                border: 1px solid #CDD8D5;
                border-radius: 10px;
                text-align: center;
                min-height: 24px;
            }}
            QProgressBar::chunk {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {PRIMARY_COLOR}, stop:1 {SECONDARY_COLOR});
                border-radius: 9px;
            }}
            QSplitter::handle {{
                background: #E4EEEB;
                border-radius: 2px;
                margin: 4px 0;
            }}
            '''
        )

    def enter_system(self) -> None:
        self.stack.setCurrentWidget(self.main_interface)

    def back_to_welcome(self) -> None:
        self.stack.setCurrentWidget(self.welcome)


def main() -> None:
    if hasattr(Qt, 'AA_EnableHighDpiScaling'):
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    if hasattr(Qt, 'AA_UseHighDpiPixmaps'):
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    app.setApplicationName('水质检测与结果判读平台')
    font = QFont('Microsoft YaHei UI', 10)
    app.setFont(font)
    window = WaterQualityGUI()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
