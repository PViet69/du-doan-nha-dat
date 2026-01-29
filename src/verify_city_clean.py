import pandas as pd
import os
import sys

# 1. Setup Path để import
# Lấy đường dẫn thư mục hiện tại (src)
current_dir = os.path.dirname(os.path.abspath(__file__))

# 2. Import module
# Vì file này nằm cùng thư mục với preprocessing.py nên thường có thể import trực tiếp
# Tuy nhiên, để an toàn khi chạy từ các thư mục khác nhau:
if current_dir not in sys.path:
    sys.path.append(current_dir)

from preprocessing import extract_location_from_address

def verify_cleaning():
    # 3. Setup đường dẫn Data (Quan trọng: Phải lùi lại 1 cấp để ra project root)
    project_root = os.path.dirname(current_dir)
    data_path = os.path.join(project_root, 'data', 'housing.csv')
    
    if not os.path.exists(data_path):
        print(f"❌ Lỗi: Không tìm thấy file data tại {data_path}")
        print(f"Current dir: {current_dir}")
        print(f"Project root suy luận: {project_root}")
        return

    print(f"Đang đọc data từ: {data_path}")
    df = pd.read_csv(data_path)
    
    print("Running new city extraction logic...")
    df_clean = extract_location_from_address(df)

    unique_cities = sorted(df_clean['City'].dropna().unique())
    
    print("\n" + "="*50)
    print(f"✅ KẾT QUẢ SAU KHI LÀM SẠCH: {len(unique_cities)} địa điểm")
    print("="*50)
    
    # In theo cột
    for i in range(0, len(unique_cities), 4):
        print(f"{unique_cities[i]:<25} {unique_cities[i+1] if i+1<len(unique_cities) else '':<25} {unique_cities[i+2] if i+2<len(unique_cities) else '':<25} {unique_cities[i+3] if i+3<len(unique_cities) else '':<25}")

if __name__ == "__main__":
    verify_cleaning()
