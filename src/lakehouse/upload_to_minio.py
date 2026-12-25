"""
Tải dữ liệu từ Local lên hệ thống lưu trữ đám mây MinIO (Data Lakehouse)
Phiên bản tối ưu: Tránh kẹt treo khi tải 30.000 file JSON
"""
import os
from minio import Minio
from minio.error import S3Error

MINIO_URL = "127.0.0.1:9000"
ACCESS_KEY = "minioadmin"
SECRET_KEY = "minioadmin"

BASE_DATA = r'e:\TLCN\RAG\data'
BRONZE_DIR = os.path.join(BASE_DATA, 'bronze')
SILVER_DIR = os.path.join(BASE_DATA, 'silver')

client = Minio(
    MINIO_URL,
    access_key=ACCESS_KEY,
    secret_key=SECRET_KEY,
    secure=False
)

def create_bucket_if_not_exists(bucket_name):
    try:
        if not client.bucket_exists(bucket_name):
            client.make_bucket(bucket_name)
            print(f"[OK] Đã tạo Bucket mới: {bucket_name}")
        else:
            print(f"ℹBucket '{bucket_name}' đã tồn tại.")
    except S3Error as err:
        print(f"Lỗi: {err}")

def upload_folder(bucket_name, folder_path, max_files=None):
    print(f"Đang tải thư mục '{folder_path}' lên bucket '{bucket_name}'...")
    if not os.path.exists(folder_path):
        return

    success_count = 0
    for root, _, files in os.walk(folder_path):
        for file in files:
            if max_files and success_count >= max_files:
                print(f"[WARN] Đã đạt giới hạn {max_files} files (Để demo cho nhanh). Dừng tải thêm.")
                return success_count
                
            local_file_path = os.path.join(root, file)
            relative_path = os.path.relpath(local_file_path, folder_path)
            object_name = relative_path.replace(os.sep, '/')
            
            try:
                client.fput_object(bucket_name, object_name, local_file_path)
                success_count += 1
                if success_count % 100 == 0:
                    print(f"  ... Đã tải {success_count} files ...")
            except S3Error as err:
                print(f"  [ERROR] Lỗi {object_name}: {err}")
    
    return success_count

if __name__ == "__main__":
    print("=== BẮT ĐẦU ĐẨY DỮ LIỆU LÊN MINIO ===")
    
    # 1. Xử lý Bronze Zone (Giới hạn 500 file để demo tránh treo máy)
    create_bucket_if_not_exists("bronze-zone")
    total_bronze = upload_folder("bronze-zone", BRONZE_DIR, max_files=500)
    print(f"Hoàn tất Bronze: {total_bronze} files\n")
    
    # 2. Xử lý Silver Zone (Tải toàn bộ vì file Parquet rất ít và gộp sẵn)
    create_bucket_if_not_exists("silver-zone")
    total_silver = upload_folder("silver-zone", SILVER_DIR)
    print(f"Hoàn tất Silver: {total_silver} files\n")
    
    print("=== HOÀN TẤT ===")
    print("Truy cập Web UI tại: http://127.0.0.1:9001 (minioadmin / minioadmin)")
