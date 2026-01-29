# ============================================================================
# NOTEBOOK: Đánh giá Model với Biểu đồ Sai số (Actual vs Predicted)
# ============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import sys
import os

# Thêm src vào path (sử dụng os.getcwd() cho Jupyter notebook)
import os
import sys

# Lấy thư mục hiện tại (notebooks/)
current_dir = os.getcwd()
# Lên một cấp để lấy project root
project_root = os.path.dirname(current_dir) if 'notebooks' in current_dir else current_dir
src_path = os.path.join(project_root, 'src')
sys.path.insert(0, src_path)

from preprocessing import full_preprocessing_pipeline

# ============================================================================
# 1. LOAD VÀ TIỀN XỬ LÝ DỮ LIỆU
# ============================================================================

# Load dữ liệu (sử dụng đường dẫn tuyệt đối)
data_path = os.path.join(project_root, 'data', 'housing.csv')
df = pd.read_csv(data_path)
print(f"Đã load {len(df)} mẫu dữ liệu")

# Preprocessing
df_clean = full_preprocessing_pipeline(df, apply_log=False, min_project_samples=5, remove_outliers=True)
print(f"Sau preprocessing: {len(df_clean)} mẫu")

# Chia dữ liệu
X = df_clean.drop(columns=['Unit_Price', 'Price'], errors='ignore')
y = df_clean['Unit_Price']  # Target là Unit_Price
areas = df_clean['Area'].values

X_train, X_test, y_train, y_test, area_train, area_test = train_test_split(
    X, y, areas, test_size=0.2, random_state=42
)

print(f"Train: {len(X_train)}, Test: {len(X_test)}")

# ============================================================================
# 2. LOAD MODEL VÀ DỰ ĐOÁN
# ============================================================================

# Load ensemble models (hoặc model đơn lẻ nếu bạn chỉ train 1 model)
models_dir = os.path.join(project_root, 'models')

try:
    # Thử load ensemble models
    xgb_model = joblib.load(os.path.join(models_dir, 'xgboost_unit_price.pkl'))
    lgb_model = joblib.load(os.path.join(models_dir, 'lightgbm_unit_price.pkl'))
    cat_model = joblib.load(os.path.join(models_dir, 'catboost_unit_price.pkl'))
    
    # Dự đoán Unit_Price từ 3 models
    y_pred_unit_xgb = xgb_model.predict(X_test)
    y_pred_unit_lgb = lgb_model.predict(X_test)
    y_pred_unit_cat = cat_model.predict(X_test)
    
    # Ensemble averaging
    y_pred_unit = (y_pred_unit_xgb + y_pred_unit_lgb + y_pred_unit_cat) / 3
    print("✅ Đã load Ensemble (XGBoost + LightGBM + CatBoost)")
    
except:
    # Nếu không có ensemble, thử load model đơn
    try:
        model = joblib.load(os.path.join(models_dir, 'xgboost_unit_price.pkl'))
        y_pred_unit = model.predict(X_test)
        print("✅ Đã load XGBoost model")
    except Exception as e:
        print(f"❌ Không tìm thấy model. Hãy huấn luyện model trước!")
        print(f"Lỗi: {e}")
        raise

# ============================================================================
# 3. CHUYỂN ĐỔI VỀ TOTAL_PRICE (Nhân với Area)
# ============================================================================

# Chuyển Unit_Price → Total_Price (tỷ VNĐ)
y_test_total = y_test * area_test / 1000  # Giá thực tế (tỷ)
y_pred_total = y_pred_unit * area_test / 1000  # Giá dự đoán (tỷ)

# Tính metrics
r2 = r2_score(y_test_total, y_pred_total)
mae = mean_absolute_error(y_test_total, y_pred_total)
rmse = np.sqrt(mean_squared_error(y_test_total, y_pred_total))

print(f"\n📊 Metrics trên Total_Price:")
print(f"R² Score: {r2:.4f}")
print(f"MAE: {mae:.3f} tỷ ({mae*1000:.0f} triệu)")
print(f"RMSE: {rmse:.3f} tỷ ({rmse*1000:.0f} triệu)")

# ============================================================================
# 4. VẼ BIỂU ĐỒ SAI SỐ (Actual vs Predicted)
# ============================================================================

plt.figure(figsize=(10, 6))

# Scatter plot: Giá thực tế vs Giá dự đoán
plt.scatter(y_test_total, y_pred_total, alpha=0.5, s=30, edgecolors='k', linewidth=0.5)

# Đường chuẩn (y = x) - Dự đoán hoàn hảo sẽ nằm trên đường này
min_val = min(y_test_total.min(), y_pred_total.min())
max_val = max(y_test_total.max(), y_pred_total.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Dự đoán hoàn hảo (y=x)')

# Labels và title
plt.xlabel('Giá thực tế (tỷ VNĐ)', fontsize=12)
plt.ylabel('Giá dự đoán (tỷ VNĐ)', fontsize=12)
plt.title(f'Biểu đồ sai số: Actual vs Predicted\nR² = {r2:.4f}, MAE = {mae:.3f} tỷ', fontsize=14, fontweight='bold')

# Legend
plt.legend(loc='upper left')

# Grid
plt.grid(True, alpha=0.3, linestyle='--')

# Annotations
plt.text(0.05, 0.95, f'Cái nào càng xa đường đỏ thì càng sai\nSố mẫu: {len(y_test_total)}', 
         transform=plt.gca().transAxes, fontsize=10, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.show()

# ============================================================================
# 5. PHÂN TÍCH SAI SỐ
# ============================================================================

# Tính sai số tuyệt đối cho từng mẫu
errors = np.abs(y_test_total - y_pred_total)

# Top 10 căn nhà dự đoán sai nhất
worst_indices = np.argsort(errors)[-10:][::-1]

print("\n❌ Top 10 căn nhà dự đoán SAI NHẤT:")
print("="*80)
for i, idx in enumerate(worst_indices, 1):
    print(f"{i}. Thực tế: {y_test_total.iloc[idx]:.2f} tỷ | Dự đoán: {y_pred_total[idx]:.2f} tỷ | Sai: {errors.iloc[idx]:.2f} tỷ ({errors.iloc[idx]*1000:.0f} triệu)")

# Top 10 căn nhà dự đoán chính xác nhất
best_indices = np.argsort(errors)[:10]

print("\n✅ Top 10 căn nhà dự đoán CHÍNH XÁC NHẤT:")
print("="*80)
for i, idx in enumerate(best_indices, 1):
    print(f"{i}. Thực tế: {y_test_total.iloc[idx]:.2f} tỷ | Dự đoán: {y_pred_total[idx]:.2f} tỷ | Sai: {errors.iloc[idx]:.3f} tỷ ({errors.iloc[idx]*1000:.0f} triệu)")

# ============================================================================
# 6. PHÂN PHỐI SAI SỐ
# ============================================================================

plt.figure(figsize=(12, 5))

# Subplot 1: Histogram của sai số
plt.subplot(1, 2, 1)
plt.hist(errors, bins=50, edgecolor='black', alpha=0.7)
plt.xlabel('Sai số tuyệt đối (tỷ VNĐ)', fontsize=11)
plt.ylabel('Số lượng', fontsize=11)
plt.title(f'Phân phối sai số\nTrung bình: {errors.mean():.3f} tỷ', fontsize=12, fontweight='bold')
plt.axvline(errors.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean = {errors.mean():.3f}')
plt.axvline(errors.median(), color='green', linestyle='--', linewidth=2, label=f'Median = {errors.median():.3f}')
plt.legend()
plt.grid(True, alpha=0.3)

# Subplot 2: Sai số theo giá thực tế
plt.subplot(1, 2, 2)
plt.scatter(y_test_total, errors, alpha=0.5, s=30, edgecolors='k', linewidth=0.5)
plt.xlabel('Giá thực tế (tỷ VNĐ)', fontsize=11)
plt.ylabel('Sai số tuyệt đối (tỷ VNĐ)', fontsize=11)
plt.title('Sai số theo giá nhà', fontsize=12, fontweight='bold')
plt.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.show()

print("\n✅ Hoàn tất phân tích!")
