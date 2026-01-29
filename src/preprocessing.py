import numpy as np
import pandas as pd
import re

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def _is_project_address(address_lower):
    """Kiểm tra xem địa chỉ có phải là dự án/khu đô thị không."""
    project_keywords = ['dự án', 'khu đô thị', 'kđt']
    return any(kw in address_lower for kw in project_keywords)

def _is_alley_address(address_lower):
    """Kiểm tra xem địa chỉ thuộc loại hẻm/ngõ không."""
    alley_keywords = ['hẻm', 'ngõ', 'ngách']
    return any(kw in address_lower for kw in alley_keywords)

def _is_street_address(address_lower):
    """Kiểm tra xem địa chỉ thuộc loại đường/phố không."""
    street_keywords = ['đường', 'phố']
    return any(kw in address_lower for kw in street_keywords)

def _extract_project_name(address_lower):
    """Trích xuất tên dự án từ địa chỉ (lấy phần trước dấu phẩy đầu tiên)."""
    parts = address_lower.split(',')
    return parts[0].strip() if parts else address_lower

# ============================================================================
# STEP 1: LOWERCASE ADDRESS
# ============================================================================

def lowercase_address(df):
    """Chuyển cột Address về chữ thường để dễ xử lý."""
    df = df.copy()
    if 'Address' in df.columns:
        df['Address_lower'] = df['Address'].str.lower()
    return df

# ============================================================================
# STEP 2: IMPUTE NUMERICAL COLUMNS
# ============================================================================

def impute_numerical_columns(df):
    """
    Điền giá trị thiếu cho các cột số theo logic:
    - Floors, Bedrooms, Bathrooms, Frontage: Dự án -> median dự án, còn lại -> giá trị mặc định
    - Access Road: Dự án -> median dự án, Hẻm -> median hẻm, Đường -> median đường, còn lại -> median tổng
    """
    df = df.copy()
    
    # Đảm bảo cột Address_lower tồn tại
    if 'Address_lower' not in df.columns:
        df = lowercase_address(df)
    
    # Thêm cột phân loại tạm thời
    df['_is_project'] = df['Address_lower'].apply(_is_project_address)
    df['_project_name'] = df['Address_lower'].apply(_extract_project_name)
    df['_is_alley'] = df['Address_lower'].apply(_is_alley_address)
    df['_is_street'] = df['Address_lower'].apply(_is_street_address)

    # --- Xử lý Floors, Bedrooms, Bathrooms ---
    for col, default_val in [('Floors', 1), ('Bedrooms', 1), ('Bathrooms', 1)]:
        if col in df.columns:
            # Tính median theo từng dự án
            project_medians = df[df['_is_project']].groupby('_project_name')[col].transform('median')
            
            # Điền cho dự án
            mask_project_missing = df['_is_project'] & df[col].isnull()
            df.loc[mask_project_missing, col] = project_medians[mask_project_missing]
            
            # Điền giá trị mặc định cho phần còn lại
            df[col] = df[col].fillna(default_val)

    # --- Xử lý Frontage ---
    if 'Frontage' in df.columns:
        project_medians_frontage = df[df['_is_project']].groupby('_project_name')['Frontage'].transform('median')
        mask_project_frontage = df['_is_project'] & df['Frontage'].isnull()
        df.loc[mask_project_frontage, 'Frontage'] = project_medians_frontage[mask_project_frontage]
        df['Frontage'] = df['Frontage'].fillna(4.2)

    # --- Xử lý Access Road ---
    if 'Access Road' in df.columns:
        # Median theo loại địa chỉ
        median_alley = df[df['_is_alley']]['Access Road'].median()
        median_street = df[df['_is_street']]['Access Road'].median()
        median_overall = df['Access Road'].median()
        project_medians_road = df[df['_is_project']].groupby('_project_name')['Access Road'].transform('median')

        # Điền cho dự án
        mask_project_road = df['_is_project'] & df['Access Road'].isnull()
        df.loc[mask_project_road, 'Access Road'] = project_medians_road[mask_project_road]
        
        # Điền cho hẻm
        mask_alley_road = df['_is_alley'] & df['Access Road'].isnull()
        df.loc[mask_alley_road, 'Access Road'] = median_alley
        
        # Điền cho đường
        mask_street_road = df['_is_street'] & df['Access Road'].isnull()
        df.loc[mask_street_road, 'Access Road'] = median_street
        
        # Điền còn lại bằng median tổng
        df['Access Road'] = df['Access Road'].fillna(median_overall)

    # Xóa cột tạm
    df = df.drop(columns=['_is_project', '_project_name', '_is_alley', '_is_street'], errors='ignore')
    
    return df

# ============================================================================
# STEP 3: ENCODE CATEGORICAL COLUMNS
# ============================================================================

def encode_categorical_columns(df):
    """
    Mã hóa các cột phân loại:
    - Legal status: Ordinal (2=Have certificate, 1=Sale contract, 0=Missing/Unknown)
    - Furniture state: Ordinal (2=Full, 1=Basic, 0=Missing)
    - House direction & Balcony direction: Target encoding theo mean(Price/Area)
    """
    df = df.copy()
    
    # Đảm bảo cột Address_lower tồn tại
    if 'Address_lower' not in df.columns:
        df = lowercase_address(df)
    df['_is_project'] = df['Address_lower'].apply(_is_project_address)

    # --- Legal Status: Ordinal Encoding ---
    if 'Legal status' in df.columns:
        legal_map = {'Have certificate': 2, 'Sale contract': 1}
        # Điền 1 cho dự án nếu thiếu, 0 cho còn lại
        df['Legal status'] = df.apply(
            lambda row: legal_map.get(row['Legal status'], 1 if row['_is_project'] else 0)
            if pd.isna(row['Legal status']) or row['Legal status'] not in legal_map 
            else legal_map[row['Legal status']],
            axis=1
        )

    # --- Furniture State: Ordinal Encoding ---
    if 'Furniture state' in df.columns:
        furniture_map = {'Full': 2, 'Basic': 1}
        df['Furniture state'] = df['Furniture state'].map(furniture_map).fillna(0).astype(int)

    # --- House Direction: Target Encoding ---
    if 'House direction' in df.columns and 'Price' in df.columns and 'Area' in df.columns:
        df['_price_per_m2'] = df['Price'] / df['Area']
        df['House direction'] = df['House direction'].fillna('Unknown')
        target_means_house = df.groupby('House direction')['_price_per_m2'].mean()
        df['House direction'] = df['House direction'].map(target_means_house)

    # --- Balcony Direction: Target Encoding ---
    if 'Balcony direction' in df.columns and 'Price' in df.columns and 'Area' in df.columns:
        if '_price_per_m2' not in df.columns:
            df['_price_per_m2'] = df['Price'] / df['Area']
        df['Balcony direction'] = df['Balcony direction'].fillna('Unknown')
        target_means_balcony = df.groupby('Balcony direction')['_price_per_m2'].mean()
        df['Balcony direction'] = df['Balcony direction'].map(target_means_balcony)

    # Xóa cột tạm
    df = df.drop(columns=['_is_project', '_price_per_m2'], errors='ignore')
    
    return df

# ============================================================================
# STEP 4: AREA PREPROCESSING (Giữ nguyên giá trị)
# ============================================================================

def preprocess_area(df):
    """Xử lý cột Area - Giữ nguyên giá trị, chỉ đảm bảo kiểu số."""
    df = df.copy()
    if 'Area' in df.columns:
        df['Area'] = pd.to_numeric(df['Area'], errors='coerce')
    return df

# ============================================================================
# STEP 5: LOG TRANSFORM (Tùy chọn)
# ============================================================================

def apply_log_transform(df, columns):
    """Áp dụng Log Transformation (log1p) cho các cột được chỉ định."""
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = np.log1p(df[col])
    return df

def reverse_log_transform(series):
    """Đảo ngược biến đổi log (expm1)."""
    return np.expm1(series)

# ============================================================================
# STEP 6: EXTRACT LOCATION COMPONENTS FROM ADDRESS
# ============================================================================

def extract_location_from_address(df):
    """
    Trích xuất các thành phần địa lý từ cột Address.
    Tạo 3 cột mới: City, District, Project_Name
    
    Định dạng địa chỉ phổ biến:
    - "Đường X, Phường Y, Quận Z, Thành phố ABC"
    - "Dự án ABC, Xã X, Huyện Y, Tỉnh Z"
    """
    df = df.copy()
    
    if 'Address' not in df.columns:
        return df
    
    # Đảm bảo Address_lower tồn tại
    if 'Address_lower' not in df.columns:
        df['Address_lower'] = df['Address'].str.lower()
    
    def _extract_city(address):
        """Trích xuất và chuẩn hóa tên Thành phố/Tỉnh."""
        if pd.isna(address):
            return 'Other'
            
        # Clean string
        def clean_text(text):
            if not isinstance(text, str): return ''
            text = text.lower().strip()
            text = text.rstrip('.') # Xóa dấu chấm cuối
            # Xóa prefix
            for prefix in ['tp.', 'tp ', 'tỉnh ', 'thành phố ']:
                if text.startswith(prefix):
                    text = text[len(prefix):].strip()
            return text

        parts = str(address).split(',')
        if not parts: return 'Other'
        
        # Candidates: Check last part, then 2nd to last part
        candidates = [clean_text(p) for p in parts[::-1] if p.strip()] # Reverse order
        
        # Mapping Dictionary (based on user data analysis)
        mapping = {
            'hồ chí minh': 'Hồ Chí Minh', 'hcm': 'Hồ Chí Minh', 'tphcm': 'Hồ Chí Minh', 'sai gon': 'Hồ Chí Minh', 'sài gòn': 'Hồ Chí Minh',
            'hà nội': 'Hà Nội', 'hn': 'Hà Nội', 'ha noi': 'Hà Nội', 'thủ đô hà nội': 'Hà Nội',
            'đà nẵng': 'Đà Nẵng',
            'hải phòng': 'Hải Phòng',
            'cần thơ': 'Cần Thơ',
            'bình dương': 'Bình Dương',
            'đồng nai': 'Đồng Nai',
            'khánh hòa': 'Khánh Hòa', 'nha trang': 'Khánh Hòa', 'cam ranh': 'Khánh Hòa',
            'bà rịa vũng tàu': 'Bà Rịa - Vũng Tàu', 'vũng tàu': 'Bà Rịa - Vũng Tàu', 'vt': 'Bà Rịa - Vũng Tàu',
            'long an': 'Long An',
            'tiền giang': 'Tiền Giang',
            'kiên giang': 'Kiên Giang', 'phú quốc': 'Kiên Giang',
            'lâm đồng': 'Lâm Đồng', 'đà lạt': 'Lâm Đồng', 'bảo lộc': 'Lâm Đồng',
            'quảng ninh': 'Quảng Ninh', 'hạ long': 'Quảng Ninh',
            'bắc ninh': 'Bắc Ninh',
            'hưng yên': 'Hưng Yên',
            'vĩnh phúc': 'Vĩnh Phúc',
            'nghệ an': 'Nghệ An', 'vinh': 'Nghệ An',
            'thanh hóa': 'Thanh Hóa',
            'bình thuận': 'Bình Thuận', 'phan thiết': 'Bình Thuận',
            'bình định': 'Bình Định', 'quy nhơn': 'Bình Định',
            'thừa thiên huế': 'Thừa Thiên Huế', 'huế': 'Thừa Thiên Huế',
            'bắc giang': 'Bắc Giang', 'hải dương': 'Hải Dương', 'thái nguyên': 'Thái Nguyên',
            'nam định': 'Nam Định', 'quảng nam': 'Quảng Nam', 'quảng ngãi': 'Quảng Ngãi', 
            'phú thọ': 'Phú Thọ', 'thái bình': 'Thái Bình', 'hà tĩnh': 'Hà Tĩnh',
            'hòa bình': 'Hòa Bình', 'bình phước': 'Bình Phước', 'tây ninh': 'Tây Ninh',
            'đắk lắk': 'Đắk Lắk', 'buôn ma thuột': 'Đắk Lắk', 'dak lak': 'Đắk Lắk',
            'hậu giang': 'Hậu Giang', 'đồng tháp': 'Đồng Tháp', 'vĩnh long': 'Vĩnh Long',
            'trà vinh': 'Trà Vinh', 'bến tre': 'Bến Tre', 'an giang': 'An Giang',
            'sóc trăng': 'Sóc Trăng', 'bạc liêu': 'Bạc Liêu', 'cà mau': 'Cà Mau',
            'kon tum': 'Kon Tum', 'gia lai': 'Gia Lai', 'pleiku': 'Gia Lai',
            'đắk nông': 'Đắk Nông', 'ninh thuận': 'Ninh Thuận', 'phan rang': 'Ninh Thuận',
            'phú yên': 'Phú Yên', 'quảng bình': 'Quảng Bình', 'quảng trị': 'Quảng Trị',
            'tuyên quang': 'Tuyên Quang', 'yên bái': 'Yên Bái', 'lào cai': 'Lào Cai',
            'điện biên': 'Điện Biên', 'lai châu': 'Lai Châu', 'sơn la': 'Sơn La',
            'hà giang': 'Hà Giang', 'cao bằng': 'Cao Bằng', 'bắc kạn': 'Bắc Kạn',
            'lạng sơn': 'Lạng Sơn', 'ninh bình': 'Ninh Bình', 'hà nam': 'Hà Nam'
        }
        
        for cand in candidates:
            # Check exact match in mapping keys
            if cand in mapping:
                return mapping[cand]
            
            # Check containment (e.g. "bình dương (gần cafe...)" contains "bình dương")
            for k, v in mapping.items():
                if k in cand:
                    return v
                    
        return 'Other'
    
    def _extract_district(address):
        """Trích xuất Quận/Huyện (phần thứ 2 từ cuối)."""
        if pd.isna(address):
            return 'Unknown'
        parts = str(address).split(',')
        if len(parts) >= 2:
            return parts[-2].strip()
        return 'Unknown'
    
    def _extract_project(address_lower):
        """Trích xuất tên dự án nếu có."""
        if pd.isna(address_lower): return None
        address_lower = str(address_lower)
        project_keywords = ['dự án', 'khu đô thị', 'kđt', 'chung cư', 'căn hộ', 'residence']
        for kw in project_keywords:
            if kw in address_lower:
                parts = address_lower.split(',')
                return parts[0].strip() if parts else None
        return None
    
    # Áp dụng trích xuất
    df['City'] = df['Address'].apply(_extract_city)
    df['District'] = df['Address'].apply(_extract_district)
    df['Project_Name'] = df['Address_lower'].apply(_extract_project)
    
    return df

# ============================================================================
# STEP 7: CASCADING LOCATION ENCODING (Chiến thuật Thác đổ)
# ============================================================================

def cascading_location_encoding(df, min_project_samples=5):
    """
    Mã hóa địa chỉ theo chiến thuật Thác đổ (Cascading Strategy).
    
    Thứ tự ưu tiên từ tổng quát đến cụ thể:
    1. Global Mean (giá trị mặc định)
    2. City Mean (ghi đè nếu có)
    3. District Mean (ghi đè nếu có, chi tiết hơn City)
    4. Project Mean (ghi đè nếu có VÀ đủ mẫu, chi tiết nhất)
    
    Args:
        df: DataFrame đã có cột City, District, Project_Name
        min_project_samples: Số lượng mẫu tối thiểu để tin tưởng giá dự án (default: 5)
    
    Returns:
        DataFrame với cột 'Location_Score' mới
    """
    df = df.copy()
    
    # Đảm bảo đã trích xuất location
    if 'City' not in df.columns or 'District' not in df.columns:
        df = extract_location_from_address(df)
    
    # Tính Unit_Price (Đơn giá) nếu chưa có
    if 'Unit_Price' not in df.columns:
        if 'Price' in df.columns and 'Area' in df.columns:
            df['Unit_Price'] = df['Price'] / df['Area']
        else:
            raise ValueError("Cần có cột 'Price' và 'Area' để tính Unit_Price")
    
    # ========== 1. Tính Target Encoding cho từng cấp độ ==========
    mean_by_city = df.groupby('City')['Unit_Price'].mean()
    mean_by_district = df.groupby('District')['Unit_Price'].mean()
    global_mean = df['Unit_Price'].mean()
    
    # Chỉ tính mean cho Project nếu có dữ liệu
    if df['Project_Name'].notna().any():
        mean_by_project = df[df['Project_Name'].notna()].groupby('Project_Name')['Unit_Price'].mean()
    else:
        mean_by_project = pd.Series(dtype=float)
    
    # ========== 2. Bắt đầu tạo cột Location_Score theo cơ chế Thác đổ ==========
    
    # Bước A: Mặc định lấy giá trị trung bình toàn cục
    df['Location_Score'] = global_mean
    
    # Bước B: Nếu có thông tin Thành phố -> Ghi đè bằng giá Thành phố
    df['_Score_City'] = df['City'].map(mean_by_city)
    df['Location_Score'] = df['_Score_City'].combine_first(df['Location_Score'])
    
    # Bước C: Nếu có thông tin Quận/Huyện -> Ghi đè bằng giá Quận (chi tiết hơn)
    df['_Score_District'] = df['District'].map(mean_by_district)
    # Chỉ ghi đè nếu Score_District không phải NaN
    mask_has_district = df['_Score_District'].notna()
    df.loc[mask_has_district, 'Location_Score'] = df.loc[mask_has_district, '_Score_District']
    
    # Bước D: Nếu có thông tin Dự án -> Ghi đè bằng giá Dự án (chi tiết nhất)
    # Chỉ tin dùng giá Dự án nếu dự án đó có đủ số lượng mẫu để tránh sai số
    if not mean_by_project.empty:
        project_counts = df['Project_Name'].value_counts()
        valid_projects = project_counts[project_counts >= min_project_samples].index
        
        # Chỉ map những dự án uy tín (đủ dữ liệu)
        mask_valid_project = df['Project_Name'].isin(valid_projects)
        df.loc[mask_valid_project, 'Location_Score'] = df.loc[mask_valid_project, 'Project_Name'].map(mean_by_project)

    # Dọn dẹp cột tạm
    df = df.drop(columns=['_Score_City', '_Score_District'], errors='ignore')
    
    return df

# ============================================================================
# STEP 7: ADVANCED FEATURE ENGINEERING
# ============================================================================

def create_interaction_features(df):
    """
    Tạo các đặc trưng tương tác (Interaction Features) để nắm bắt mối quan hệ phi tuyến.
    
    Features created:
    - Frontage_x_AccessRoad: Mặt tiền rộng trên đường lớn có giá trị cao theo cấp số nhân
    - Total_Floor_Area: Tổng diện tích sàn sử dụng (Area * Floors)
    """
    df = df.copy()
    
    # Feature 1: Frontage x Access Road (Interaction)
    if 'Frontage' in df.columns and 'Access Road' in df.columns:
        df['Frontage_x_AccessRoad'] = df['Frontage'] * df['Access Road']
    
    # Feature 2: Total Floor Area (Diện tích sử dụng thực tế)
    if 'Area' in df.columns and 'Floors' in df.columns:
        df['Total_Floor_Area'] = df['Area'] * df['Floors']
    
    return df


def create_polynomial_features(df):
    """
    Tạo các đặc trưng đa thức (Polynomial Features) để nắm bắt quan hệ phi tuyến.
    
    Features created:
    - Relative_Road_Width: Độ rộng đường vào so với trung bình quận/huyện
    - Area_Squared: Diện tích bình phương (biệt thự có giá tăng theo cấp số nhân)
    """
    df = df.copy()
    
    # Feature 1: Relative Road Width (So với trung bình khu vực)
    if 'Access Road' in df.columns and 'District' in df.columns:
        district_avg_road = df.groupby('District')['Access Road'].transform('mean')
        df['Relative_Road_Width'] = df['Access Road'] / (district_avg_road + 0.1)  # +0.1 tránh chia 0
    
    # Feature 2: Area Squared (Nắm bắt giá trị phi tuyến của BĐS lớn)
    if 'Area' in df.columns:
        df['Area_Squared'] = df['Area'] ** 2
    
    return df


def create_binned_features(df):
    """
    Tạo các đặc trưng phân nhóm (Binned Features) để phân loại BĐS.
    
    Features created:
    - Area_Category: [Nhỏ: 0-30m2, Vừa: 30-80m2, Lớn: 80-150m2, Biệt thự: 150+m2]
    - Frontage_Category: [Hẻm xe máy: 0-3m, Hẻm xe hơi: 3-6m, Mặt tiền: 6+m]
    """
    df = df.copy()
    
    # Feature 1: Area Category (Phân loại theo diện tích)
    if 'Area' in df.columns:
        df['Area_Category'] = pd.cut(
            df['Area'], 
            bins=[0, 30, 80, 150, float('inf')],
            labels=[0, 1, 2, 3],  # Ordinal encoding
            include_lowest=True
        ).astype(int)
    
    # Feature 2: Frontage Category (Phân loại theo mặt tiền)
    if 'Frontage' in df.columns:
        df['Frontage_Category'] = pd.cut(
            df['Frontage'],
            bins=[0, 3, 6, float('inf')],
            labels=[0, 1, 2],  # 0=Hẻm xe máy, 1=Hẻm xe hơi, 2=Mặt tiền
            include_lowest=True
        ).astype(int)
    
    return df

# ============================================================================
# STEP 8: REMOVE OUTLIERS (LỌC NHIỄU)
# ============================================================================

def remove_outliers_iqr(df):
    """
    Loại bỏ các giá trị nhiễu (outliers) cực đoan dựa trên miền giá trị thực tế.
    - Price: < 500 triệu hoặc > 100 tỷ -> Xóa
    - Area: < 10m2 hoặc > 1000m2 -> Xóa
    """
    df = df.copy()
    initial_len = len(df)
    
    if 'Price' in df.columns:
        # Giới hạn cứng cho Bất động sản (tránh các mẫu nhập sai đơn vị)
        df = df[(df['Price'] >= 0.5) & (df['Price'] <= 100)]
    
    if 'Area' in df.columns:
        df = df[(df['Area'] >= 10) & (df['Area'] <= 1000)]
        
    print(f"Đã loại bỏ {initial_len - len(df)} mẫu nhiễu (outliers).")
    return df

# ============================================================================
# MASTER PIPELINE
# ============================================================================

def full_preprocessing_pipeline(df, apply_log=False, log_columns=None, min_project_samples=5, remove_outliers=False):
    """
    Hàm tổng hợp chạy toàn bộ quy trình tiền xử lý dữ liệu.
    
    Args:
        df: DataFrame gốc
        apply_log: Có áp dụng log transform không (default: False)
        log_columns: Danh sách cột cần log (default: ['Price', 'Area'])
        min_project_samples: Số mẫu tối thiểu để tin tưởng giá dự án (default: 5)
        remove_outliers: Có thực hiện lọc nhiễu không (default: False)
    
    Returns:
        DataFrame đã được tiền xử lý hoàn chỉnh
    """
    if log_columns is None:
        log_columns = ['Price', 'Area']
    
    # Bước 0: Loại bỏ Outliers (QUAN TRỌNG: Làm trước khi tính toán thống kê)
    if remove_outliers:
        df = remove_outliers_iqr(df)

    # Bước 1: Lowercase Address
    df = lowercase_address(df)
    
    # Bước 2: Xử lý Area
    df = preprocess_area(df)
    
    # Bước 3: Điền giá trị số
    df = impute_numerical_columns(df)
    
    # Bước 4: Mã hóa categorical
    df = encode_categorical_columns(df)
    
    # Bước 5: Trích xuất City, District, Project từ Address
    df = extract_location_from_address(df)
    
    # Bước 6: Cascading Location Encoding (Chiến thuật Thác đổ)
    df = cascading_location_encoding(df, min_project_samples=min_project_samples)
    
    # Bước 7: Advanced Feature Engineering (QUAN TRỌNG: Làm sau khi có Location_Score)
    df = create_interaction_features(df)
    df = create_polynomial_features(df)
    df = create_binned_features(df)
    
    # Bước 8: Log transform (tùy chọn)
    if apply_log:
        df = apply_log_transform(df, log_columns)
    
    # Tạo Unit_Price nếu chưa có (cho target transformation)
    if 'Price' in df.columns and 'Area' in df.columns and 'Unit_Price' not in df.columns:
        # Price đang ở đơn vị TỶ VNĐ → Nhân 1000 để convert sang TRIỆU VNĐ
        # Unit_Price = (Price * 1000 triệu) / Area (m²) = triệu/m²
        df['Unit_Price'] = (df['Price'] * 1000) / df['Area']
    
    # Xóa các cột phụ không cần thiết cho model (GIỮ LẠI Unit_Price)
    columns_to_drop = ['Address_lower', 'Address', 'City', 'District', 'Project_Name']
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns], errors='ignore')
    
    return df

