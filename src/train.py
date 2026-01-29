"""
Module Train: Chia dữ liệu và huấn luyện ensemble models dự đoán giá nhà đất.
Hỗ trợ: XGBoost, LightGBM, CatBoost và Ensemble (averaging).
Target: Unit_Price (giá/m²) thay vì Price tổng.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
import joblib

# Import preprocessing từ cùng thư mục src
from preprocessing import full_preprocessing_pipeline

# ============================================================================
# CẤU HÌNH
# ============================================================================

# Đường dẫn
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'housing.csv')
MODELS_PATH = os.path.join(PROJECT_ROOT, 'models')

# Tham số chia dữ liệu
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ============================================================================
# HÀM CHIA DỮ LIỆU
# ============================================================================

def load_and_preprocess_data(data_path=DATA_PATH, remove_outliers=True):
    """Load dữ liệu và preprocessing."""
    print(f"Đang load dữ liệu từ: {data_path}")
    df = pd.read_csv(data_path)
    print(f"Số lượng mẫu ban đầu: {len(df)}")
    
    df_clean = full_preprocessing_pipeline(df, apply_log=False, min_project_samples=5, remove_outliers=remove_outliers)
    print(f"Số lượng mẫu sau xử lý: {len(df_clean)}")
    
    return df_clean


def split_data(df, target_column='Unit_Price', test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """
    Chia dữ liệu thành tập Train và Test.
    Target mặc định: Unit_Price thay vì Price.
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' không tồn tại. Có: {df.columns.tolist()}")
    
    # Tách Features và Target
    X = df.drop(columns=[target_column, 'Price'], errors='ignore')
    y = df[target_column]
    areas = df['Area'].values  # Lưu để convert Unit_Price → Price
    
    # Chia dữ liệu
    X_train, X_test, y_train, y_test, area_train, area_test = train_test_split(
        X, y, areas, test_size=test_size, random_state=random_state
    )
    
    print(f"\n=== Kết quả chia dữ liệu ===")
    print(f"Tập Train: {len(X_train)} mẫu ({len(X_train)/len(df)*100:.1f}%)")
    print(f"Tập Test:  {len(X_test)} mẫu ({len(X_test)/len(df)*100:.1f}%)")
    print(f"Số features: {X_train.shape[1]}")
    print(f"Target: {target_column}")
    
    return X_train, X_test, y_train, y_test, area_train, area_test


# ============================================================================
# HÀM HUẤN LUYỆN MODELS
# ============================================================================

def train_xgboost(X_train, y_train, X_test, y_test, params=None):
    """Huấn luyện XGBoost Regressor."""
    if params is None:
        params = {
            'n_estimators': 500,
            'max_depth': 6,
            'learning_rate': 0.05,
            'min_child_weight': 3,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': RANDOM_STATE,
            'early_stopping_rounds': 50,
            'n_jobs': -1
        }
    
    print("\n=== Huấn luyện XGBoost ===")
    model = xgb.XGBRegressor(**params)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    
    return model


def train_lightgbm(X_train, y_train, X_test, y_test, params=None):
    """Huấn luyện LightGBM Regressor."""
    if params is None:
        params = {
            'n_estimators': 500,
            'max_depth': 6,
            'learning_rate': 0.05,
            'num_leaves': 31,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': RANDOM_STATE,
            'n_jobs': -1,
            'verbose': -1
        }
    
    print("\n=== Huấn luyện LightGBM ===")
    model = lgb.LGBMRegressor(**params)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)])
    
    return model


def train_catboost(X_train, y_train, X_test, y_test, params=None):
    """Huấn luyện CatBoost Regressor."""
    if params is None:
        params = {
            'iterations': 500,
            'depth': 6,
            'learning_rate': 0.05,
            'l2_leaf_reg': 3,
            'random_state': RANDOM_STATE,
            'verbose': 50
        }
    
    print("\n=== Huấn luyện CatBoost ===")
    model = CatBoostRegressor(**params)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    
    return model


def train_ensemble(X_train, y_train, X_test, y_test):
    """
    Huấn luyện Ensemble (XGBoost + LightGBM + CatBoost).
    Kết hợp dự đoán bằng averaging đơn giản.
    """
    print("\n" + "="*60)
    print("=== BẮT ĐẦU HUẤN LUYỆN ENSEMBLE (3 MODELS) ===")
    print("="*60)
    
    # Train all 3 models
    xgb_model = train_xgboost(X_train, y_train, X_test, y_test)
    lgb_model = train_lightgbm(X_train, y_train, X_test, y_test)
    cat_model = train_catboost(X_train, y_train, X_test, y_test)
    
    # Store models
    models = {
        'xgboost': xgb_model,
        'lightgbm': lgb_model,
        'catboost': cat_model
    }
    
    return models


def evaluate_model(model, X_train, y_train, X_test, y_test, model_name="Model"):
    """Đánh giá model và in kết quả."""
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    metrics = {
        'train_r2': r2_score(y_train, y_train_pred),
        'train_mae': mean_absolute_error(y_train, y_train_pred),
        'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
        'test_r2': r2_score(y_test, y_test_pred),
        'test_mae': mean_absolute_error(y_test, y_test_pred),
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred))
    }
    
    print(f"\n=== {model_name} - Kết quả ===")
    print(f"Train R²: {metrics['train_r2']:.4f} | MAE: {metrics['train_mae']:.4f} | RMSE: {metrics['train_rmse']:.4f}")
    print(f"Test  R²: {metrics['test_r2']:.4f} | MAE: {metrics['test_mae']:.4f} | RMSE: {metrics['test_rmse']:.4f}")
    
    return metrics


def evaluate_ensemble(models, X_train, y_train, X_test, y_test):
    """Đánh giá ensemble bằng averaging."""
    # Predictions from each model
    y_train_preds = [model.predict(X_train) for model in models.values()]
    y_test_preds = [model.predict(X_test) for model in models.values()]
    
    # Ensemble averaging
    y_train_ensemble = np.mean(y_train_preds, axis=0)
    y_test_ensemble = np.mean(y_test_preds, axis=0)
    
    metrics = {
        'train_r2': r2_score(y_train, y_train_ensemble),
        'train_mae': mean_absolute_error(y_train, y_train_ensemble),
        'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_ensemble)),
        'test_r2': r2_score(y_test, y_test_ensemble),
        'test_mae': mean_absolute_error(y_test, y_test_ensemble),
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_ensemble))
    }
    
    print(f"\n{'='*60}")
    print("=== ENSEMBLE (Averaging) - Kết quả ===")
    print(f"{'='*60}")
    print(f"Train R²: {metrics['train_r2']:.4f} | MAE: {metrics['train_mae']:.4f} triệu/m² | RMSE: {metrics['train_rmse']:.4f}")
    print(f"Test  R²: {metrics['test_r2']:.4f} | MAE: {metrics['test_mae']:.4f} triệu/m² | RMSE: {metrics['test_rmse']:.4f}")
    
    return metrics


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    # 1. Load và tiền xử lý
    df_clean = load_and_preprocess_data(remove_outliers=True)
    
    # 2. Chia dữ liệu (Target: Unit_Price)
    X_train, X_test, y_train, y_test, area_train, area_test = split_data(df_clean, target_column='Unit_Price')
    
    # 3. Huấn luyện Ensemble
    models = train_ensemble(X_train, y_train, X_test, y_test)
    
    # 4. Đánh giá từng model
    for name, model in models.items():
        evaluate_model(model, X_train, y_train, X_test, y_test, model_name=name.upper())
    
    # 5. Đánh giá Ensemble
    ensemble_metrics = evaluate_ensemble(models, X_train, y_train, X_test, y_test)
    
    # 6. Lưu models
    os.makedirs(MODELS_PATH, exist_ok=True)
    for name, model in models.items():
        model_path = os.path.join(MODELS_PATH, f'{name}_unit_price.pkl')
        joblib.dump(model, model_path)
        print(f"✅ Đã lưu {name} tại: {model_path}")
    
    print("\n" + "="*60)
    print("🎉 HOÀN TẤT HUẤN LUYỆN ENSEMBLE!")
    print("="*60)
