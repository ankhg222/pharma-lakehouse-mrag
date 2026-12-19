# Danh sách Tài khoản & Truy cập Hệ thống Docker (Data Lakehouse)

Dưới đây là thông tin truy cập Web UI của 3 cơ sở dữ liệu đã được triển khai trên nền tảng Docker:

### 1. MinIO (Lưu trữ Dữ liệu Thô - Bronze/Silver)
- **Truy cập Web UI:** [http://localhost:9001](http://localhost:9001)
- **Tài khoản (Username):** `minioadmin`
- **Mật khẩu (Password):** `minioadmin`
- **Vai trò:** Quản lý các file Parquet và dữ liệu thô.

### 2. Neo4j (Không gian Logic - Graph DB)
- **Truy cập Web UI:** [http://localhost:7474](http://localhost:7474)
- **Tài khoản (Username):** `neo4j`
- **Mật khẩu (Password):** `neo4jpassword`
- **Vai trò:** Hiển thị biểu đồ (Node & Edge) quản lý các luật tương tác thuốc, chống chỉ định.

### 3. Qdrant (Không gian Ngữ nghĩa - Vector DB)
- **Truy cập Web UI:** [http://localhost:6333/dashboard](http://localhost:6333/dashboard)
- **Tài khoản/Mật khẩu:** *(Không yêu cầu - Mở trực tiếp)*
- **Vai trò:** Quản lý hàng chục ngàn vector biểu diễn ngữ nghĩa của văn bản y khoa.
