"""
Streamlit App: Giao diện huấn luyện và đánh giá ensemble models dự đoán giá nhà đất.
Hỗ trợ: XGBoost, LightGBM, CatBoost, và Ensemble.
Target: Unit_Price (giá/m²).
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
import joblib

# Thêm src vào path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)
from src.preprocessing import full_preprocessing_pipeline

# ============================================================================
# CẤU HÌNH TRANG
# ============================================================================

st.set_page_config(
    page_title="🏠 Dự đoán Giá Nhà Đất - Ensemble",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS
st.markdown("""
<style>
    .main-header {font-size: 2.5rem; font-weight: bold; color: #1E88E5; text-align: center;}
    .stButton > button {background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); color: white; font-weight: bold;}
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">🏠 Dự đoán Giá Nhà Đất - Ensemble ML Dashboard</p>', unsafe_allow_html=True)

# ============================================================================
# SIDEBAR
# ============================================================================

st.sidebar.header("🤖 Chọn thuật toán")
model_choice = st.sidebar.radio(
    "Model",
    ["XGBoost", "LightGBM", "CatBoost", "Ensemble (Cả 3)"],
    index=3,
    help="Ensemble kết hợp sức mạnh của cả 3 models"
)

st.sidebar.header("⚙️ Hyperparameters")
n_estimators = st.sidebar.slider("Số cây (iterations)", 100, 2000, 500, 100)
max_depth = st.sidebar.slider("Độ sâu", 3, 12, 6, 1)
learning_rate = st.sidebar.slider("Learning rate", 0.01, 0.2, 0.05, 0.01)

st.sidebar.header("📂 Dữ liệu")
remove_outliers_flag = st.sidebar.checkbox("🧹 Lọc nhiễu", value=True)
test_size = st.sidebar.slider("Tỷ lệ Test (%)", 10, 40, 20, 5)
random_state = st.sidebar.number_input("Random Seed", 0, 999, 42)

# ============================================================================
# LOAD DATA
# ============================================================================

@st.cache_data
def load_data(remove_outliers):
    data_path = os.path.join(PROJECT_ROOT, 'data', 'housing.csv')
    df = pd.read_csv(data_path)
    df_clean = full_preprocessing_pipeline(df, apply_log=False, min_project_samples=5, remove_outliers=remove_outliers)
    
    # FIX: Tính lại Unit_Price đúng đơn vị (triệu/m²)
    # Price đang ở đơn vị TỶ → nhân 1000 để convert sang TRIỆU
    if 'Price' in df_clean.columns and 'Area' in df_clean.columns:
        df_clean['Unit_Price'] = (df_clean['Price'] * 1000) / df_clean['Area']
    
    return df, df_clean

# ============================================================================
# TABS
# ============================================================================

tab1, tab2, tab3 = st.tabs(["📊 Dữ liệu", "🚀 Huấn luyện", "🎯 Dự đoán"])

# ----- TAB 1: DATA -----
with tab1:
    st.header("📊 Dữ liệu")
    df_raw, df_clean = load_data(remove_outliers_flag)
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Tổng mẫu", f"{len(df_raw):,}")
    col2.metric("Sau lọc", f"{len(df_clean):,}", delta=f"-{len(df_raw)-len(df_clean)}")
    col3.metric("Features", len(df_clean.columns) - 2)  # -2 vì có Price và Unit_Price
    col4.metric("Giá TB", f"{df_clean['Price'].mean():.2f} tỷ")
    
    st.info("🎯 **Target**: `Unit_Price` (giá/m²) thay vì `Price` tổng để cải thiện accuracy\n\n"
            "🔬 **Advanced Features**: Đã tạo 6 features mới (Interaction, Polynomial, Binning)")
    
    st.dataframe(df_clean.head(50), use_container_width=True)
    
    fig = px.histogram(df_clean, x='Unit_Price', nbins=50, title="Phân phối Đơn giá (triệu/m²)")
    st.plotly_chart(fig, use_container_width=True)

# ----- TAB 2: TRAINING -----
with tab2:
    st.header(f"🚀 Huấn luyện {model_choice}")
    
    if st.button("🚀 BẮT ĐẦU HUẤN LUYỆN", type="primary", use_container_width=True):
        df_raw, df_clean = load_data(remove_outliers_flag)
        
        # Chia dữ liệu
        X = df_clean.drop(columns=['Unit_Price', 'Price'], errors='ignore')
        y = df_clean['Unit_Price']
        areas = df_clean['Area'].values
        
        X_train, X_test, y_train, y_test, area_train, area_test = train_test_split(
            X, y, areas, test_size=test_size/100, random_state=random_state
        )
        
        st.info(f"Train: {len(X_train):,} | Test: {len(X_test):,} | Features: {X_train.shape[1]}")
        
        # Tham số chung
        params_xgb = {
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'learning_rate': learning_rate,
            'early_stopping_rounds': 50,
            'random_state': random_state,
            'n_jobs': -1
        }
        
        params_lgb = {
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'learning_rate': learning_rate,
            'num_leaves': 31,
            'random_state': random_state,
            'verbose': -1
        }
        
        params_cat = {
            'iterations': n_estimators,
            'depth': max_depth,
            'learning_rate': learning_rate,
            'random_state': random_state,
            'verbose': False
        }
        
        results = {}
        
        with st.spinner("Đang huấn luyện..."):
            # Train based on selection
            if model_choice == "XGBoost" or model_choice == "Ensemble (Cả 3)":
                xgb_model = xgb.XGBRegressor(**params_xgb)
                xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
                results['XGBoost'] = xgb_model
            
            if model_choice == "LightGBM" or model_choice == "Ensemble (Cả 3)":
                lgb_model = lgb.LGBMRegressor(**params_lgb)
                lgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)])
                results['LightGBM'] = lgb_model
            
            if model_choice == "CatBoost" or model_choice == "Ensemble (Cả 3)":
                cat_model = CatBoostRegressor(**params_cat)
                cat_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
                results['CatBoost'] = cat_model
        
        # Evaluate each model
        st.success("## 🎉 Kết quả Huấn luyện")
        
        # Tính metrics trên cả Unit_Price và Total_Price  
        metrics_all = {}
        for name, model in results.items():
            # Dự đoán Unit_Price (triệu/m²)
            y_train_pred_unit = model.predict(X_train)
            y_test_pred_unit = model.predict(X_test)
            
            # Chuyển đổi về Total_Price (tỷ VNĐ)
            # Unit_Price (triệu/m²) * Area (m²) = Total_Price (triệu) → /1000 = tỷ
            y_train_pred_total = y_train_pred_unit * area_train / 1000  
            y_test_pred_total = y_test_pred_unit * area_test / 1000
            
            # Actual Total_Price (tỷ VNĐ)
            y_train_total = y_train.values * area_train / 1000
            y_test_total = y_test.values * area_test / 1000
            
            metrics_all[name] = {
                # Metrics trên Unit_Price (giá/m²)
                'unit_train_r2': r2_score(y_train, y_train_pred_unit),
                'unit_test_r2': r2_score(y_test, y_test_pred_unit),
                'unit_test_mae': mean_absolute_error(y_test, y_test_pred_unit),
                'unit_test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred_unit)),
                
                # Metrics trên Total_Price (tổng giá - tỷ VNĐ)
                'total_train_r2': r2_score(y_train_total, y_train_pred_total),
                'total_test_r2': r2_score(y_test_total, y_test_pred_total),
                'total_test_mae': mean_absolute_error(y_test_total, y_test_pred_total),
                'total_test_rmse': np.sqrt(mean_squared_error(y_test_total, y_test_pred_total))
            }
        
        # Ensemble prediction if multiple models
        if len(results) > 1:
            # Unit_Price ensemble
            y_test_preds_unit = [model.predict(X_test) for model in results.values()]
            y_test_ensemble_unit = np.mean(y_test_preds_unit, axis=0)
            y_train_preds_unit = [model.predict(X_train) for model in results.values()]
            y_train_ensemble_unit = np.mean(y_train_preds_unit, axis=0)
            
            # Total_Price ensemble
            y_train_ensemble_total = y_train_ensemble_unit * area_train / 1000
            y_test_ensemble_total = y_test_ensemble_unit * area_test / 1000
            
            metrics_all['ENSEMBLE'] = {
                'unit_train_r2': r2_score(y_train, y_train_ensemble_unit),
                'unit_test_r2': r2_score(y_test, y_test_ensemble_unit),
                'unit_test_mae': mean_absolute_error(y_test, y_test_ensemble_unit),
                'unit_test_rmse': np.sqrt(mean_squared_error(y_test, y_test_ensemble_unit)),
                
                'total_train_r2': r2_score(y_train_total, y_train_ensemble_total),
                'total_test_r2': r2_score(y_test_total, y_test_ensemble_total),
                'total_test_mae': mean_absolute_error(y_test_total, y_test_ensemble_total),
                'total_test_rmse': np.sqrt(mean_squared_error(y_test_total, y_test_ensemble_total))
            }
        
        # Display metrics in columns
        st.markdown("### 📊 Metrics trên Unit_Price (Đơn giá - triệu/m²)")
        cols = st.columns(len(metrics_all))
        for i, (name, metrics) in enumerate(metrics_all.items()):
            with cols[i]:
                st.markdown(f"**{name}**")
                st.metric("R² (Test)", f"{metrics['unit_test_r2']:.4f}")
                st.metric("MAE", f"{metrics['unit_test_mae']:.2f} tr/m²")
                st.metric("RMSE", f"{metrics['unit_test_rmse']:.2f} tr/m²")
        
        st.markdown("---")
        st.markdown("### 💰 Metrics trên Total_Price (Tổng giá - tỷ VNĐ)")
        st.info("⭐ **Đây là metrics quan trọng** - phản ánh sai số thực tế người mua quan tâm")
        cols2 = st.columns(len(metrics_all))
        for i, (name, metrics) in enumerate(metrics_all.items()):
            with cols2[i]:
                st.markdown(f"**{name}**")
                st.metric("R² (Test)", f"{metrics['total_test_r2']:.4f}", 
                         delta=f"{metrics['total_test_r2'] - metrics['total_train_r2']:.4f}")
                st.metric("MAE", f"{metrics['total_test_mae']:.3f} tỷ",
                         help=f"{metrics['total_test_mae']*1000:.0f} triệu VNĐ")
                st.metric("RMSE", f"{metrics['total_test_rmse']:.3f} tỷ",
                         help=f"{metrics['total_test_rmse']*1000:.0f} triệu VNĐ")
        
        # Comparison chart
        st.markdown("---")
        st.subheader("📊 So sánh R² Score (Total_Price)")
        fig_compare = go.Figure()
        for name, metrics in metrics_all.items():
            fig_compare.add_trace(go.Bar(
                name=name,
                x=['Train R²', 'Test R²'],
                y=[metrics['total_train_r2'], metrics['total_test_r2']],
                text=[f"{metrics['total_train_r2']:.3f}", f"{metrics['total_test_r2']:.3f}"],
                textposition='auto'
            ))
        fig_compare.update_layout(
            barmode='group', 
            height=400,
            title="R² Score trên Total_Price (càng cao càng tốt, max = 1.0)"
        )
        st.plotly_chart(fig_compare, use_container_width=True)
        
        # Feature Importance
        if 'XGBoost' in results:
            st.subheader("📈 Feature Importance")
            importance_df = pd.DataFrame({
                'Feature': X_train.columns,
                'Importance': results['XGBoost'].feature_importances_
            }).sort_values('Importance', ascending=True)
            
            fig_imp = px.bar(importance_df, x='Importance', y='Feature', orientation='h')
            st.plotly_chart(fig_imp, use_container_width=True)
        
        # Store in session
        st.session_state['models'] = results
        st.session_state['features'] = X_train.columns.tolist()
        
        # Auto save models after training
        os.makedirs(os.path.join(PROJECT_ROOT, 'models'), exist_ok=True)
        for name, model in results.items():
            path = os.path.join(PROJECT_ROOT, 'models', f'{name.lower()}_unit_price.pkl')
            joblib.dump(model, path)
        st.success(f"✅ Đã tự động lưu {len(results)} models vào thư mục `models/`!")
    
    # Manual save button (outside training block)
    st.markdown("---")
    if 'models' in st.session_state:
        if st.button("💾 LƯU LẠI MODELS", help="Lưu lại các models đã train vào thư mục models/"):
            os.makedirs(os.path.join(PROJECT_ROOT, 'models'), exist_ok=True)
            saved_count = 0
            for name, model in st.session_state['models'].items():
                path = os.path.join(PROJECT_ROOT, 'models', f'{name.lower()}_unit_price.pkl')
                joblib.dump(model, path)
                saved_count += 1
            st.success(f"✅ Đã lưu {saved_count} models: {', '.join(st.session_state['models'].keys())}")
            st.info(f"📂 Đường dẫn: `{os.path.join(PROJECT_ROOT, 'models')}`")

# ----- TAB 3: PREDICTION -----
with tab3:
    st.header("🎯 Dự đoán Giá Nhà")
    
    if 'models' not in st.session_state:
        st.warning("⚠️ Vui lòng huấn luyện model trước (Tab 'Huấn luyện')")
    else:
        st.subheader("Nhập thông tin căn nhà:")
        
        # Address input
        address = st.text_input(
            "📍 Địa chỉ", 
            value="Đường Nguyễn Văn Linh, Phường Tân Thuận Tây, Quận 7, Hồ Chí Minh",
            help="Nhập địa chỉ đầy đủ để tự động tính Location_Score"
        )
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**🏗️ Thông tin cơ bản**")
            area = st.number_input("Diện tích (m²)", 20.0, 500.0, 60.0, step=5.0)
            frontage = st.number_input("Mặt tiền (m)", 0.0, 50.0, 4.5, step=0.5)
            access_road = st.number_input("Đường vào (m)", 0.0, 50.0, 6.0, step=0.5)
        
        with col2:
            st.markdown("**🏠 Cấu trúc**")
            floors = st.number_input("Số tầng", 1, 10, 3)
            bedrooms = st.number_input("Phòng ngủ", 1, 10, 3)
            bathrooms = st.number_input("Phòng tắm", 1, 10, 3)
        
        with col3:
            st.markdown("**📋 Pháp lý & Nội thất**")
            legal_status = st.selectbox(
                "Pháp lý", 
                [2, 1, 0], 
                format_func=lambda x: {2:"✅ Sổ đỏ", 1:"📄 HĐ mua bán", 0:"❓ Chưa rõ"}[x],
                index=0
            )
            furniture = st.selectbox(
                "Nội thất", 
                [2, 1, 0], 
                format_func=lambda x: {2:"✨ Đầy đủ", 1:"🛋️ Cơ bản", 0:"🔲 Không"}[x],
                index=1
            )
            house_dir = st.selectbox(
                "Hướng nhà",
                ["Đông", "Tây", "Nam", "Bắc", "Đông - Bắc", "Đông - Nam", "Tây - Bắc", "Tây - Nam"],
                index=4
            )
        
        if st.button("🔮 DỰ ĐOÁN GIÁ", type="primary", use_container_width=True):
            with st.spinner("Đang xử lý địa chỉ và tính toán..."):
                # Tạo DataFrame với dữ liệu nhập vào
                input_data = pd.DataFrame([{
                    'Address': address,
                    'Area': area,
                    'Frontage': frontage if frontage > 0 else np.nan,
                    'Access Road': access_road if access_road > 0 else np.nan,
                    'House direction': house_dir,
                    'Balcony direction': house_dir,  # Giả định cùng hướng
                    'Floors': floors,
                    'Bedrooms': bedrooms,
                    'Bathrooms': bathrooms,
                    'Legal status': {2: "Have certificate", 1: "Sale contract", 0: "Unknown"}[legal_status],
                    'Furniture state': {2: "Full", 1: "Basic", 0: "Empty"}[furniture],
                    'Price': 5.0  # Dummy value, sẽ bị bỏ qua
                }])
                
                # Chạy qua preprocessing pipeline để encode Address → Location_Score
                try:
                    processed = full_preprocessing_pipeline(
                        input_data, 
                        apply_log=False, 
                        min_project_samples=5, 
                        remove_outliers=False
                    )
                    
                    # Chuẩn bị features cho prediction
                    # Lấy các features model cần (trừ Unit_Price và Price)
                    feature_cols = st.session_state['features']
                    
                    # Kiểm tra xem có thiếu features không
                    missing_cols = set(feature_cols) - set(processed.columns)
                    if missing_cols:
                        st.error(f"❌ Thiếu các features: {missing_cols}")
                        st.stop()
                    
                    input_features = processed[feature_cols]
                    
                    # Dự đoán với tất cả models
                    st.success("## 💰 KẾT QUẢ DỰ ĐOÁN")
                    
                    predictions = {}
                    for name, model in st.session_state['models'].items():
                        unit_price_pred = model.predict(input_features)[0]
                        total_price_pred = unit_price_pred * area / 1000  # Convert to tỷ
                        predictions[name] = {'unit': unit_price_pred, 'total': total_price_pred}
                    
                    # Ensemble if multiple models
                    if len(predictions) > 1:
                        avg_unit = np.mean([p['unit'] for p in predictions.values()])
                        avg_total = avg_unit * area / 1000
                        predictions['ENSEMBLE'] = {'unit': avg_unit, 'total': avg_total}
                    
                    # Hiển thị kết quả chính (ENSEMBLE hoặc model duy nhất)
                    main_pred = predictions.get('ENSEMBLE', list(predictions.values())[0])
                    main_name = 'ENSEMBLE' if 'ENSEMBLE' in predictions else list(predictions.keys())[0]
                    
                    st.markdown(f"### 🏆 Dự đoán chính ({main_name})")
                    
                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        st.metric(
                            "💵 Đơn giá (Unit Price)", 
                            f"{main_pred['unit']:.1f} triệu/m²",
                            help="Giá trị mỗi m² đất"
                        )
                    with col_b:
                        st.metric(
                            "� Diện tích", 
                            f"{area:.1f} m²",
                            help="Diện tích căn nhà"
                        )
                    with col_c:
                        st.metric(
                            "�� Tổng giá (Total Price)", 
                            f"{main_pred['total']:.2f} tỷ",
                            help=f"{main_pred['total']*1000:.0f} triệu VNĐ"
                        )
                    
                    # Công thức tính
                    st.info(
                        f"**📊 Công thức**: "
                        f"{main_pred['unit']:.1f} triệu/m² × {area:.1f} m² = "
                        f"**{main_pred['unit'] * area:.0f} triệu** = "
                        f"**{main_pred['total']:.2f} tỷ VNĐ**"
                    )
                    
                    # So sánh các models (nếu có nhiều hơn 1)
                    if len(predictions) > 1:
                        st.markdown("---")
                        st.subheader("📊 So sánh các Models")
                        cols = st.columns(len(predictions))
                        for i, (name, pred) in enumerate(predictions.items()):
                            with cols[i]:
                                st.markdown(f"**{name}**")
                                st.write(f"Đơn giá: {pred['unit']:.1f} tr/m²")
                                st.write(f"Tổng: {pred['total']:.2f} tỷ")
                    
                    # Hiển thị thông tin địa chỉ đã encode
                    with st.expander("🔍 Chi tiết Location Encoding"):
                        st.write(f"**Địa chỉ gốc**: {address}")
                        if 'Location_Score' in processed.columns:
                            st.write(f"**Location_Score**: {processed['Location_Score'].values[0]:.4f}")
                            st.info("Location_Score càng cao → Vị trí càng đắt đỏ")
                        
                        # Hiển thị một số features quan trọng
                        important_features = ['Area', 'Frontage', 'Access Road', 'Total_Floor_Area', 
                                            'Frontage_x_AccessRoad', 'Location_Score']
                        available_features = [f for f in important_features if f in processed.columns]
                        if available_features:
                            st.dataframe(processed[available_features], use_container_width=True)
                    
                    # Warning nếu giá quá cao hoặc thấp
                    ensemble_price = predictions.get('ENSEMBLE', list(predictions.values())[0])['total']
                    if ensemble_price > 50:
                        st.warning("⚠️ Giá dự đoán rất cao (>50 tỷ). Hãy kiểm tra lại thông tin nhập vào.")
                    elif ensemble_price < 1:
                        st.warning("⚠️ Giá dự đoán khá thấp (<1 tỷ). Hãy kiểm tra lại diện tích và vị trí.")
                    
                except Exception as e:
                    st.error(f"❌ Lỗi khi xử lý: {str(e)}")
                    st.info("💡 Hãy đảm bảo địa chỉ có định dạng: Đường X, Phường Y, Quận/Huyện Z, Tỉnh/Thành phố")

# Footer
st.markdown("---")
st.markdown("<div style='text-align:center;color:gray'>🏠 Ensemble ML Dashboard | XGBoost + LightGBM + CatBoost</div>", unsafe_allow_html=True)
