# Hướng dẫn Đóng gói Dữ liệu lên Google Drive & Cài đặt lại Đồ án trên Máy mới

Tài liệu này hướng dẫn cách **đóng gói gọn nhẹ toàn bộ dữ liệu runtime (~8,2 GB)** để tải lên **Google Drive**, sau đó kết hợp với mã nguồn trên nhánh **`Kan`** của GitHub để bất kỳ máy tính Windows nào cũng có thể dựng lại và chạy **100% giống hệt máy gốc** (FastAPI Gateway, Qdrant `250.573` vector, Neo4j 2 tầng, MinIO, ảnh khoanh đỏ BBox, DSPy, Dify và toàn bộ bộ đánh giá `548` câu) mà **không phải crawl hay nạp lại dữ liệu từ đầu**.

---

## Tổng quan 2 thành phần cần có

| Thành phần | Nguồn lấy | Dung lượng | Chứa gì bên trong? |
| :--- | :--- | :---: | :--- |
| **1. Mã nguồn sạch** | GitHub nhánh `Kan` | ~15 MB | Toàn bộ `src/`, `unified_eval/`, `docs/`, `notebooks/`, `docker-compose.yml`, `requirements.txt`, log kết quả JSON |
| **2. Gói dữ liệu runtime** | Google Drive (4 file `.zip` + 1 file `.yml`) | ~8,2 GB | DB đã nạp sẵn (`docker_volumes/`), model embedding (`bge-m3-med-vi/`), kho ảnh VPP & Surya (`image_pipeline/`, `surya_layout/`), Silver Parquet & Gold Inverted Index (`data/silver/`, `data/gold/`), và file cấu hình Dify DSL |

> **Vì sao tách thành 4 file `.zip` thay vì nén 1 cục 30 GB?**
> - Loại bỏ toàn bộ dữ liệu crawl thô (`15 GB` trong `data/` + `5,7 GB` trong `src/scrapers/`) và môi trường ảo `.venv/` (không chạy chéo máy được).
> - Chia nhỏ thành từng gói 150 MB – 4 GB giúp upload/download Google Drive ổn định, không bị đứt mạng giữa chừng.

---

## PHẦN A — DÀNH CHO MÁY GỐC (Đóng gói & Đưa lên Google Drive)

### Bước 1: Dừng Docker trước khi đóng gói DB *(BẮT BUỘC)*
Nếu đang chạy Qdrant/Neo4j/MinIO, phải tắt hẳn để không bị lỗi khóa file cơ sở dữ liệu khi nén:
```powershell
cd E:\TLCN\RAG
docker compose down
```

### Bước 2: Chạy lệnh PowerShell đóng gói 4 file `.zip` vào `F:\RAG_Drive_Package`
*(Khuyên dùng **7-Zip** nếu đã cài vì nén nhanh gấp 5 lần và hỗ trợ file > 2 GB tốt hơn `Compress-Archive` mặc định của Windows.)*

#### Cách 1: Dùng 7-Zip *(Khuyên dùng — nhanh & không bị giới hạn 2 GB của Windows Zip)*
```powershell
$OUT = "F:\RAG_Drive_Package"
New-Item -ItemType Directory -Force -Path $OUT | Out-Null
cd E:\TLCN\RAG

# Gói 1: Toàn bộ DB Qdrant + Neo4j + MinIO đã nạp sẵn (~4.3 GB -> nén còn ~2.5 GB)
& "C:\Program Files\7-Zip\7z.exe" a -tzip "$OUT\01_docker_volumes.zip" docker_volumes

# Gói 2: Model Embedding BGE-M3 offline (~2.2 GB)
& "C:\Program Files\7-Zip\7z.exe" a -tzip "$OUT\02_bge_m3_med_vi.zip" bge-m3-med-vi

# Gói 3: Kho ảnh sạch VPP, ảnh khoanh đỏ BBox và 6.730 vùng cắt Surya (~1.6 GB)
& "C:\Program Files\7-Zip\7z.exe" a -tzip "$OUT\03_image_assets.zip" image_pipeline surya_layout

# Gói 4: Tầng Silver Parquet (86 MB) + Tầng Gold Chỉ mục ngược ảnh (~150 MB)
& "C:\Program Files\7-Zip\7z.exe" a -tzip "$OUT\04_silver_gold_data.zip" data\silver data\gold
```

#### Cách 2: Dùng Python có sẵn trong `.venv` *(nếu máy chưa cài 7-Zip — hỗ trợ chuẩn ZIP64 > 4 GB)*
```powershell
cd E:\TLCN\RAG
.venv\Scripts\python.exe -c "
import os, zipfile

out_dir = r'F:\RAG_Drive_Package'
os.makedirs(out_dir, exist_ok=True)

packages = {
    '01_docker_volumes.zip': ['docker_volumes'],
    '02_bge_m3_med_vi.zip': ['bge-m3-med-vi'],
    '03_image_assets.zip': ['image_pipeline', 'surya_layout'],
    '04_silver_gold_data.zip': [os.path.join('data', 'silver'), os.path.join('data', 'gold')],
}

for zname, folders in packages.items():
    zpath = os.path.join(out_dir, zname)
    print('Packing:', zpath)
    with zipfile.ZipFile(zpath, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for folder in folders:
            for root, _, files in os.walk(folder):
                for fn in files:
                    full = os.path.join(root, fn)
                    zf.write(full, arcname=full)
    print('  Done:', round(os.path.getsize(zpath) / 1024 / 1024, 1), 'MB')
"
```

### Bước 3: Xuất cấu hình Chatbot Dify (`05_dify_workflow.yml`)
1. Mở giao diện Dify trên máy gốc → vào App Chatbot Dược phẩm của nhóm.
2. Chọn menu `...` (góc trên bên phải) → **Export DSL** → lưu thành `F:\RAG_Drive_Package\05_dify_workflow.yml` (~20 KB).

### Bước 4: Tải lên Google Drive
1. Tạo thư mục `Pharma_MRAG_Package` trên Google Drive.
2. Upload 5 file từ `F:\RAG_Drive_Package\`:
   - `01_docker_volumes.zip`
   - `02_bge_m3_med_vi.zip`
   - `03_image_assets.zip`
   - `04_silver_gold_data.zip`
   - `05_dify_workflow.yml`
3. **Lưu ý bảo mật:** **KHÔNG** đưa file `.env` (chứa `LLAMA_CLOUD_API_KEY`) lên Google Drive công khai.

---

## PHẦN B — DÀNH CHO MÁY MỚI (Tải về, Ghép với nhánh `Kan` & Chạy ngay)

### Yêu cầu cài sẵn trên máy mới (Windows 10/11, RAM ≥ 16 GB)
1. **Git**: https://git-scm.com/downloads
2. **Python 3.11**: https://www.python.org/downloads/
3. **Docker Desktop**: https://www.docker.com/products/docker-desktop/
4. **Ollama** *(chạy LLM cục bộ cho DSPy)*: https://ollama.com/download

---

### Bước 1: Chuẩn bị đúng đường dẫn `E:\TLCN\RAG`
Một số script trong đồ án dùng đường dẫn gốc `E:\TLCN\RAG`.
- **Trường hợp 1 (Máy mới có ổ `E:`):** Tạo thư mục `E:\TLCN` rồi clone thẳng vào đó.
- **Trường hợp 2 (Máy mới chỉ có ổ `C:` hoặc `D:`):** Tạo thư mục bất kỳ (ví dụ `D:\DoAn\TLCN`), rồi mở **Command Prompt (CMD)** chạy 1 dòng lệnh ánh xạ thành ổ ảo `E:` *(không cần sửa bất kỳ dòng code nào)*:
  ```cmd
  mkdir D:\DoAn\TLCN
  subst E: D:\DoAn
  ```

### Bước 2: Clone mã nguồn từ GitHub nhánh `Kan`
```powershell
cd E:\TLCN
git clone -b Kan https://github.com/KhoiQuang81/pharma-data-lakehouse-rag.git RAG
cd E:\TLCN\RAG
```

### Bước 3: Tải 4 file `.zip` từ Google Drive và giải nén thẳng vào `E:\TLCN\RAG`
Giải nén lần lượt `01_docker_volumes.zip`, `02_bge_m3_med_vi.zip`, `03_image_assets.zip`, `04_silver_gold_data.zip` vào đúng thư mục gốc `E:\TLCN\RAG\`.

Sau khi giải nén xong, kiểm tra cấu trúc thư mục `E:\TLCN\RAG\` phải có đủ:
```text
E:\TLCN\RAG\
├── src\                  (từ GitHub)
├── unified_eval\         (từ GitHub)
├── docker_volumes\       (từ 01_docker_volumes.zip)
├── bge-m3-med-vi\        (từ 02_bge_m3_med_vi.zip)
├── image_pipeline\       (từ 03_image_assets.zip)
├── surya_layout\         (từ 03_image_assets.zip)
└── data\
    ├── silver\           (từ 04_silver_gold_data.zip)
    └── gold\             (từ 04_silver_gold_data.zip)
```

### Bước 4: Tạo môi trường ảo Python & tải model Ollama
```powershell
cd E:\TLCN\RAG
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\pip.exe install -r requirements.txt

# Tải mô hình Qwen2.5 3B cho DSPy Router & Answer
ollama pull qwen2.5:3b
```
*(Tùy chọn)* Nếu muốn chạy lại script `upgrade_silver_llamaparse_55.py`, tạo file `.env` tại `E:\TLCN\RAG\.env` với nội dung:
```env
LLAMA_CLOUD_API_KEY=your_llamacloud_api_key_here
```

### Bước 5: Khởi động toàn bộ hệ thống
1. **Mở Docker Desktop**, sau đó bật 3 cơ sở dữ liệu (Qdrant, Neo4j, MinIO):
   ```powershell
   cd E:\TLCN\RAG
   docker compose up -d
   ```
2. **Khởi chạy FastAPI Gateway (cổng `8001`):**
   ```powershell
   cd E:\TLCN\RAG
   .venv\Scripts\python.exe -m uvicorn src.api.api_gateway:app --host 0.0.0.0 --port 8001
   ```
3. **Kiểm tra hệ thống đã sống 100%:**
   - Mở trình duyệt vào: `http://localhost:8001/health` → thấy Qdrant, Neo4j, MinIO đều `connected` là thành công.
   - Mở Swagger API: `http://localhost:8001/docs`.

### Bước 6: Khôi phục giao diện Chatbot Dify *(nếu chạy Dify trên máy mới)*
1. Khởi chạy Dify bằng Docker (xem thêm [docs/notes/HUONG_DAN_MO_CHATBOT_DIFY.md](notes/HUONG_DAN_MO_CHATBOT_DIFY.md)).
2. Vào Dify Studio → **Import DSL file** → chọn file `05_dify_workflow.yml`.
3. Kiểm tra lại trong phần Custom Tool của Dify trỏ đúng về `http://host.docker.internal:8001` (OpenAPI Schema lấy từ `src/api/dify_tool_schema.json`).

### Bước 7: Chạy kiểm chứng nhanh trên máy mới
```powershell
cd E:\TLCN\RAG

# 1. Kiểm chứng bộ đánh giá hợp nhất 548 câu
.venv\Scripts\python.exe unified_eval\verify_unified_parity.py

# 2. Chạy Live Demo 3 bước DSPy (Trước vs. Sau DSPy)
.venv\Scripts\python.exe src\dspy_module\demo_dspy_live.py

# 3. Chạy đối chuẩn công bằng 200 câu với LlamaIndex
.venv\Scripts\python.exe src\evaluation\eval_llamaindex_200_fair.py
```

---

## PHẦN C — Các lỗi thường gặp khi chuyển sang máy mới & Cách xử lý nhanh

| Lỗi thường gặp | Nguyên nhân | Cách khắc phục |
| :--- | :--- | :--- |
| `FileNotFoundError: E:\TLCN\RAG\...` | Máy mới không có ổ `E:` | Chạy `subst E: D:\DoAn` (ổ ảo sẽ tồn tại ngay lập tức) |
| Qdrant hoặc Neo4j báo lỗi DB corrupt khi khởi động | Quên chạy `docker compose down` trước khi nén `docker_volumes/` | Tắt Docker trên máy gốc rồi nén lại `01_docker_volumes.zip` |
| Dify báo `Connection refused` khi gọi cổng `8001` | Dify chạy trong container Docker nên không thấy `localhost:8001` | Đổi URL Tool trong Dify thành `http://host.docker.internal:8001` |
| DSPy báo lỗi không gọi được Ollama | Chưa mở Ollama hoặc chưa tải model `qwen2.5:3b` | Chạy `ollama pull qwen2.5:3b` và kiểm tra `http://localhost:11434` |
