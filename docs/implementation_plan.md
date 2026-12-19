# Kế hoạch Triển khai MinIO Object Storage (Tầng Bronze)

Tuyệt vời! Máy có Docker là chúng ta có thể dựng MinIO lên chuẩn Enterprise trong 3 nốt nhạc. Kế hoạch cụ thể để biến đồ án thành một Data Lakehouse thực thụ như sau:

## Proposed Changes

### 1. Dựng Server MinIO bằng Docker
Tôi sẽ chạy một lệnh Docker để tải và khởi động MinIO chạy ngầm trên máy bạn.
- Cổng truy cập API: `9000` (để code Python đẩy/kéo file).
- Cổng giao diện Web UI: `9001` (để bạn mở trình duyệt lên xem file như Google Drive).
- Tài khoản đăng nhập (Access Key): `admin`
- Mật khẩu (Secret Key): `password`
- Dữ liệu vật lý sẽ được ánh xạ (mount) an toàn vào thư mục `e:\TLCN\RAG\minio_data` để dù có xóa Docker, dữ liệu vẫn không mất.

### 2. Cài đặt thư viện Python
Cài đặt thư viện `minio` SDK chính thức cho Python để code giao tiếp được với MinIO.
- Lệnh: `pip install minio`

### 3. Viết kịch bản tự động tải dữ liệu (Ingestion Script)
- **[NEW] `src/utils/minio_ingestion.py`**: Tôi sẽ viết một script Python cực ngắn để:
  - Tự động kết nối vào MinIO Server.
  - Tạo bucket có tên là `bronze` (đại diện cho tầng Bronze Raw Zone).
  - Quét toàn bộ 16.000 file đang có trong `e:\TLCN\RAG\data` và bốc thẳng lên MinIO giữ nguyên cấu trúc thư mục (Ví dụ: `bronze/msd/file.json`, `bronze/duoc_thu/page_1.png`).

## Open Questions
- Thư mục ánh xạ dữ liệu của MinIO tôi định để ở `e:\TLCN\RAG\minio_data` cho an toàn (ổ E có vẻ trống nhiều). Bạn có đồng ý với đường dẫn này không?

> [!IMPORTANT]
> **User Review Required:** Bạn hãy bấm **Proceed / Approve** để tôi tự động gõ lệnh Docker dựng server và ném hết 16.000 file dữ liệu của bạn lên "Đám mây cục bộ" (Local Cloud) này nhé! Sẽ rất ngầu khi biểu diễn cho giảng viên xem đấy!
