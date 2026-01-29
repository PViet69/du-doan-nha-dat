# 📚 Chiến Thuật Xử Lý Dữ Liệu & Training

## 🎯 Mục Tiêu Chính

Dự đoán **giá nhà đất** với độ chính xác cao nhất có thể, đặc biệt tập trung vào:
- **Total_Price** (tổng giá): Metrics quan trọng nhất - phản ánh sai số thực tế người mua quan tâm
- Xử lý dữ liệu thiếu (~30-70% missing values trong một số cột)
- Tận dụng thông tin địa lý từ địa chỉ

---

## 📊 PREPROCESSING PIPELINE (`preprocessing.py`)

### Tổng Quan
```
Raw Data → Clean → Encode → Feature Engineering → Unit_Price Target → Ready for Training
```

### 1️⃣ **Imputation (Điền giá trị thiếu)**

#### Vấn đề:
- `Frontage`, `Access Road`, `Bedrooms`, `Bathrooms`: Missing 30-70%
- Không thể xóa vì mất quá nhiều data

#### Giải pháp: **Cascading Imputation** (Thác đổ)
```python
# Ưu tiên theo mức độ tin cậy:
1. Project Median (nếu thuộc dự án cụ thể)
   → Tin cậy nhất vì các căn trong cùng dự án rất đồng nhất
   
2. Location-based Median (Hẻm/Đường)
   → Hẻm thường hẹp hơn, đường rộng hơn
   
3. Global Median
   → Fallback cuối cùng
```

**Ví dụ**:
```
Căn nhà: "Dự án Vinhomes, ..."
- Frontage missing → Lấy median của tất cả căn Vinhomes khác
- Bedrooms missing → Lấy median của dự án Vinhomes

Căn nhà: "Hẻm 123, Đường X, ..."  
- Access Road missing → Lấy median của tất cả căn ở Hẻm
```

---

### 2️⃣ **Categorical Encoding**

#### A. Ordinal Encoding (Có thứ tự logic)
```python
Legal status:
- "Have certificate" = 2 (Tốt nhất)
- "Sale contract"    = 1 (Trung bình)
- Missing/Unknown    = 0 (Kém)

Furniture state:
- "Full"  = 2
- "Basic" = 1  
- Missing = 0
```

#### B. Target Encoding (Theo giá trị trung bình Price)
```python
Direction (Hướng nhà/ban công):
- Đông → 0.115 (giá cao)
- Nam  → 0.092
- Bắc  → 0.075
- Tây  → 0.053 (giá thấp - nắng chiều)

# Tại sao? Vì hướng nhà ảnh hưởng trực tiếp đến giá!
```

---

### 3️⃣ **Location Encoding: Cascading Strategy** ⭐ (QUAN TRỌNG NHẤT!)

#### Vấn đề:
- Địa chỉ có 30,000+ giá trị unique → Không thể one-hot encode
- Nhưng location là yếu tố quan trọng nhất với giá nhà!

#### Giải pháp: **Cascading Location Score**
```python
# Trích xuất từ địa chỉ:
Address: "Dự án Vinhomes Ocean Park 3, Xã Ngọc Hồi, Thanh Trì, Hà Nội"
↓
City:    "Hà Nội"
District: "Thanh Trì"  
Project:  "Vinhomes Ocean Park 3"

# Tính Location_Score theo thứ tự ưu tiên:
Location_Score = Project_Mean > District_Mean > City_Mean > Global_Mean
                 └─────────┘    └───────────┘   └────────┘   └─────────┘
                  Cụ thể nhất    Trung bình      Tổng quát    Fallback
```

**Ví dụ thực tế**:
```
Project "Vinhomes Ocean Park 3" có 500 căn:
- Median price/m² = 120 triệu/m²
→ Location_Score = 0.120

Căn nhà không thuộc dự án, chỉ biết "Quận 7, TP.HCM":
- Median price/m² Quận 7 = 95 triệu/m²
- Median price/m² TP.HCM = 80 triệu/m²
→ Location_Score = 0.095 (ưu tiên District)
```

**Tại sao hiệu quả?**
- Biến 30,000 địa chỉ unique → 1 con số duy nhất
- Vẫn giữ được thông tin quan trọng về vị trí
- Tự động xử lý địa chỉ mới (unseen data)

---

### 4️⃣ **Advanced Feature Engineering**

#### A. Interaction Features (Tương tác giữa các features)
```python
Total_Floor_Area = Area × Floors
# Tại sao? Căn 50m² × 4 tầng khác hoàn toàn căn 200m² × 1 tầng!

Price_per_Bedroom = Location_Score × Bedrooms
# Tại sao? 3 phòng ở Vinhomes ≠ 3 phòng ở ngoại thành

Access_Quality = Access Road × Frontage  
# Tại sao? Mặt tiền 10m + đường 20m = VÀNG!
```

#### B. Polynomial Features
```python
Area² = Area × Area
# Tại sao? Mối quan hệ giá-diện tích không tuyến tính!
# Ví dụ: 200m² không đắt gấp đôi 100m²
```

#### C. Binned Features (Phân nhóm)
```python
Area_bin:
- Small:  < 50m²  → 0
- Medium: 50-100m² → 1  
- Large:  > 100m² → 2

# Tại sao? Giúp model học pattern theo nhóm
```

---

### 5️⃣ **Target Transformation** ⭐ (CHIẾN THUẬT QUAN TRỌNG!)

#### Vấn đề ban đầu:
```
Model dự đoán PRICE trực tiếp:
- Căn 50m²,  giá 3 tỷ  → Dự đoán 5 tỷ → SAI 2 tỷ! ❌
- Căn 200m², giá 20 tỷ → Dự đoán 22 tỷ → SAI 2 tỷ (nhưng % sai nhỏ hơn!)

→ Model bị bias về căn lớn!
```

#### Giải pháp: **Unit_Price Target**
```python
Target = Unit_Price = (Price × 1000 triệu) / Area (m²) = triệu/m²

# Dự đoán:
Unit_Price_predicted = model.predict(X)

# Convert về Total_Price khi cần:
Total_Price = Unit_Price_predicted × Area / 1000  # tỷ VNĐ
```

**Tại sao tốt hơn?**
```
Model dự đoán UNIT_PRICE:
- Căn 50m²:  100 tr/m² → Dự đoán 110 tr/m² → Sai 10 tr/m² × 50m² = 500 triệu
- Căn 200m²: 100 tr/m² → Dự đoán 110 tr/m² → Sai 10 tr/m² × 200m² = 2 tỷ

→ Model học đồng đều cho mọi kích thước! ✅
```

---

## 🤖 TRAINING STRATEGY (`train.py`)

### 1️⃣ **Ensemble Learning** (Kết hợp 3 models)

#### Tại sao không dùng 1 model duy nhất?
```
XGBoost:  Mạnh về feature importance, nhanh
LightGBM: Tốc độ training nhanh nhất, xử lý missing tốt
CatBoost: Xử lý categorical tốt nhất, ít overfitting

→ Ensemble = Trung bình cộng cả 3
→ Giảm variance, tăng stability!
```

#### Công thức:
```python
prediction_ensemble = (pred_xgb + pred_lgb + pred_cat) / 3
```

---

### 2️⃣ **Hyperparameters Tuning**

#### Chiến thuật chính:
```python
n_estimators = 500-2000
# Nhiều cây → Học kỹ hơn, nhưng chậm hơn

max_depth = 6-8  
# Độ sâu vừa phải → Tránh overfitting

learning_rate = 0.05
# Học từ từ → Chính xác hơn

early_stopping_rounds = 50
# Dừng sớm nếu không cải thiện → Tránh overfitting
```

---

### 3️⃣ **Metrics Quan Trọng**

#### A. Metrics trên Unit_Price (triệu/m²)
```
MAE:  ~17-18 triệu/m²
RMSE: ~25 triệu/m²
R²:   ~0.79

→ Đánh giá mức độ model học tốt target
```

#### B. Metrics trên Total_Price (tỷ VNĐ) ⭐ QUAN TRỌNG NHẤT!
```
MAE:  ~0.95 tỷ = 950 triệu VNĐ
RMSE: ~1.3 tỷ
R²:   ~0.64

→ Sai số thực tế người mua quan tâm!
```

**Giải thích**:
- Căn nhà giá trung bình: 5-6 tỷ
- Sai số trung bình: ~950 triệu (~16%)
- Chấp nhận được vì:
  + Data có nhiều noise
  + Thiếu features quan trọng (vị trí chính xác GPS, nội thất, ...)
  + Giá nhà phụ thuộc yếu tố chủ quan

---

## 🎯 WORKFLOW TỔNG THỂ

```mermaid
graph TD
    A[Raw CSV Data] --> B[Preprocessing Pipeline]
    B --> C[Unit_Price Target]
    C --> D1[XGBoost]
    C --> D2[LightGBM]
    C --> D3[CatBoost]
    D1 --> E[Ensemble Averaging]
    D2 --> E
    D3 --> E
    E --> F[Unit_Price Predicted]
    F --> G[Total_Price = Unit_Price × Area / 1000]
    G --> H[Metrics Evaluation]
```

---

## 📈 KẾT QUẢ CỦA STRATEGY

### Before vs After:

**Before** (Dự đoán Price trực tiếp):
- R²: ~0.50-0.60
- MAE: Bias về căn lớn
- RMSE: Rất lớn cho căn đắt tiền

**After** (Unit_Price Target + Ensemble + Advanced Features):
- R² (Unit_Price): ~0.79 ✅
- R² (Total_Price): ~0.64 ✅  
- MAE: ~950 triệu cho giá trung bình 5-6 tỷ (~16%) ✅
- Đồng đều cho mọi kích thước căn ✅

---

## 🚀 HƯỚNG CẢI THIỆN TIẾP THEO

1. **Thêm Features**:
   - GPS coordinates (lat, lon) thay vì text address
   - Khoảng cách đến trung tâm, trường học, bệnh viện
   - Năm xây dựng
   - Loại hình nhà (biệt thự, nhà phố, chung cư)

2. **Advanced Models**:
   - Neural Networks với embedding cho location
   - Stacking ensemble thay vì simple averaging
   - Feature selection để loại bỏ features không quan trọng

3. **Data Augmentation**:
   - Thu thập thêm data (hiện 30k mẫu)
   - Crawl định kỳ để update giá thị trường

---

## 📚 TÀI LIỆU THAM KHẢO

- **Cascading Strategy**: Kỹ thuật xử lý categorical với cardinality cao
- **Target Encoding**: Mean encoding based on target variable
- **Ensemble Learning**: Bagging vs Boosting vs Stacking
- **Target Transformation**: Unit_Price normalization for fair comparison

---

## 💡 KEY TAKEAWAYS

1. ✅ **Location** là yếu tố quan trọng nhất → Cascading Strategy
2. ✅ **Unit_Price target** giúp model học đồng đều
3. ✅ **Ensemble** giảm overfitting và tăng stability
4. ✅ **Advanced features** (interaction, polynomial) tăng R²
5. ✅ **Metrics trên Total_Price** mới là metrics thực sự quan trọng!
