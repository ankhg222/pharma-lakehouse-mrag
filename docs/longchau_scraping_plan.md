# Kế Hoạch & Chiến Lược Cào Dữ Liệu Thuốc — Nhà Thuốc Long Châu

Tài liệu này chi tiết hóa chiến lược cào và đóng gói dữ liệu từ website **Nhà Thuốc Long Châu** (`nhathuoclongchau.com.vn`), đưa dữ liệu nguyên bản vào **Tầng Bronze (Raw Zone)** của hệ thống Data Lakehouse Multimodal RAG Dược Phẩm.

---

## 1. Bối Cảnh & Vai Trò Trong Data Lakehouse

Trong kiến trúc tổng thể của hệ thống:
- **Nguồn dữ liệu**: Website Nhà Thuốc Long Châu (`nhathuoclongchau.com.vn`).
- **Mức độ tin cậy (`trust_score`)**: `0.75` (dữ liệu thương mại, phong phú về tên sản phẩm, dạng bào chế và giá cả).
- **Tầng đích tiếp nhận**: **Tầng Bronze (Raw Zone)** lưu dưới dạng JSON nguyên bản.
- **Ứng dụng ở các tầng sau**:
  - **Tầng Silver**: Làm sạch, NER trích xuất thực thể Thuốc, Bệnh, Tên thương mại (`CommercialName`), Hoạt chất (`Ingredient`).
  - **Tầng Gold**:
    - **Knowledge Graph (Neo4j)**: Tạo các Node `CommercialName`, `Drug`, `Ingredient` và quan hệ `(CommercialName)-[:IS_A]->(Drug)`, `(Drug)-[:CONTRAINDICATED_IN]->(Disease)`.
    - **Vector DB (Qdrant)**: Lưu trữ các đoạn mô tả chi tiết, hướng dẫn sử dụng và FAQ phục vụ Dense Search.

---

## 2. Điểm Khác Biệt & Lợi Thế Kỹ Thuật (Next.js Data Extraction)

Website Nhà Thuốc Long Châu được xây dựng trên nền tảng **Next.js**. Toàn bộ dữ liệu sản phẩm đã được Server-Side Render (SSR) và nhúng sẵn trong thẻ Script chứa JSON data:

```html
<script id="__NEXT_DATA__" type="application/json">
  { "props": { "pageProps": { "product": { ... } } } }
</script>
```

### Lợi thế:
1. **Không phụ thuộc vào HTML DOM/CSS Selector**: Không bị gãy crawler khi giao diện web thay đổi class CSS hay layout HTML.
2. **Dữ liệu cấu trúc sạch (Structured Data)**: Trích xuất trực tiếp JSON chuẩn từ backend của Long Châu với độ chính xác 100%.
3. **Tốc độ xử lý cực nhanh**: Chỉ cần regex tìm block `__NEXT_DATA__` và `json.loads()`, không cần parse HTML cây phức tạp bằng BeautifulSoup hay Selenium/Playwright.

---

## 3. Quy Trình 2 Giai Đoạn (Two-Phase Scraping Architecture)

```
                       ┌──────────────────────────────────────────┐
                       │  GIAI ĐOẠN 1: Khám Phá URL (Discovery)    │
                       │  01_discover_urls.py                     │
                       └────────────────────┬─────────────────────┘
                                            │
                                            ▼
                                ┌───────────────────────┐
                                │ url_queue_longchau.json│
                                │ (Resume-Safe Queue)   │
                                └───────────┬───────────┘
                                            │
                                            ▼
                       ┌──────────────────────────────────────────┐
                       │  GIAI ĐOẠN 2: Cào & Đóng Gói Bronze      │
                       │  02_scrape_bronze.py                     │
                       └────────────────────┬─────────────────────┘
                                            │
                                            ▼
                       ┌──────────────────────────────────────────┐
                       │  🥉 TẦNG BRONZE (MinIO / Local Storage)  │
                       │  bronze/longchau/<sku>_<hash>.json       │
                       └──────────────────────────────────────────┘
```

### Giai đoạn 1: Khám phá toàn bộ URL (`01_discover_urls.py`)
- Quét qua danh mục A-Z theo đường dẫn: `https://nhathuoclongchau.com.vn/thuoc/tra-cuu-thuoc-a-z?alphabet={A..Z}&page={1..N}`.
- Mỗi trang trả về danh sách `items` (20 sản phẩm/trang) và `totalCount` (tổng số sản phẩm của chữ cái đó).
- Tự động tính số trang $N = \lceil \text{totalCount} / 20 \rceil$ và quét vét cạn toàn bộ URL.
- Lưu tập hợp URL vào file trạng thái `url_queue_longchau.json`.

### Giai đoạn 2: Cào dữ liệu chi tiết tầng Bronze (`02_scrape_bronze.py`)
- Lần lượt đọc từng URL ở trạng thái `pending` trong `url_queue_longchau.json`.
- Tải trang chi tiết sản phẩm (ví dụ: `https://nhathuoclongchau.com.vn/thuoc/smecta-2236.html`).
- Bóc tách đối tượng `pageProps` từ thẻ `__NEXT_DATA__`.
- Đóng gói Record Bronze kèm Metadata chuẩn hóa.
- Lưu file JSON vào thư mục `bronze/longchau/`.
- Cập nhật trạng thái URL thành `done` (hoặc `failed` nếu gặp lỗi HTTP/Network).

---

## 4. Quản Lý Trạng Thái Queue (Resume-Safe Queue Management)

File `url_queue_longchau.json` lưu trữ danh sách các URL cần cào kèm trạng thái để đảm bảo **khả năng dừng/chạy lại an toàn (Resume-Safe)**:

```json
{
  "https://nhathuoclongchau.com.vn/thuoc/smecta-2236.html": {
    "status": "done",
    "updated_at": "2026-09-05T14:30:00Z",
    "attempts": 1,
    "error": null
  },
  "https://nhathuoclongchau.com.vn/thuoc/clorpheniramin-4-200v-4228.html": {
    "status": "pending",
    "updated_at": "2026-09-05T14:30:00Z",
    "attempts": 0,
    "error": null
  }
}
```

---

## 5. Chuẩn Đóng Gói Dữ Liệu Tầng Bronze (Bronze Metadata Schema)

Mỗi file JSON lưu tại `bronze/longchau/{sku}_{slug_hash}.json` tuân thủ đúng yêu cầu kiến trúc của đồ án:

```json
{
  "source_name": "Nhà Thuốc Long Châu",
  "trust_score": 0.75,
  "source_url": "https://nhathuoclongchau.com.vn/thuoc/smecta-2236.html",
  "ingestion_timestamp": "2026-09-05T14:35:10.123456Z",
  "file_hash": "a1b2c3d4e5f6...",
  "raw_data": {
    "product": {
      "sku": "00006780",
      "webName": "Thuốc bột pha hỗn dịch uống Smecta...",
      "name": "SMECTA ORANGE & VANILLA 3G IPSEN 30 GÓI",
      "registNum": "VN-12345-20",
      "manufactor": "Beaufour Ipsen Industrie",
      "producer": "Ipsen",
      "brand": "Smecta",
      "dosageForm": "Bột pha hỗn dịch uống",
      "ingredient": [
        {
          "ingredientId": 18061,
          "name": "Diosmectite",
          "shortDescription": "3g"
        }
      ],
      "indications": "Điều trị triệu chứng tiêu chảy cấp và mãn tính...",
      "contraindication": "Chống chỉ định cho bệnh nhân quá mẫn với Diosmectite...",
      "adverseEffect": "Tác dụng phụ có thể gây táo bón...",
      "warning": "Thận trọng khi dùng cho trẻ em dưới 2 tuổi...",
      "usage": "Pha 1 gói vào 50ml nước...",
      "prescription": true,
      "categories": [ ... ]
    },
    "breadcrumbs": [ ... ],
    "faq": [ ... ],
    "content": "..."
  }
}
```

### Các trường dữ liệu cốt lõi thu thập được:
- **Thông tin định danh**: `sku`, `name`, `webName`, `registNum` (Số đăng ký bộ Y tế).
- **Thành phần Dược lý**: `ingredient` (Danh sách hoạt chất + hàm lượng).
- **Y khoa & Sử dụng**: `indications` (Chỉ định), `contraindication` (Chống chỉ định), `adverseEffect` (Tác dụng phụ), `warning` (Cảnh báo), `usage` (Liều dùng), `prescription` (Thuốc kê đơn hay không).
- **Phân loại & Thương hiệu**: `categories`, `brand`, `manufactor`, `producer`, `brandOrigin`.

---

## 6. Cấu Trúc Mã Nguồn Module Scraper

```
Project/
├── longchau_scraping_plan.md        # File kế hoạch chiến lược này
├── pipeline_architecture copy.md    # Tài liệu kiến trúc đồ án
├── bronze/                          # Thư mục chứa dữ liệu thô Tầng Bronze
│   └── longchau/                    # Chứa các file raw JSON cào được
└── longchau_scraper/                # Mã nguồn module cào Long Châu
    ├── config.py                    # Cấu hình URLs, Headers, Delays, Storage paths
    ├── 01_discover_urls.py          # Script khám phá URL A-Z
    ├── 02_scrape_bronze.py          # Script cào chi tiết & lưu Bronze JSON
    ├── url_queue_longchau.json      # File lưu trạng thái cào (tự sinh)
    ├── requirements.txt             # Thư viện phụ thuộc Python
    └── README.md                    # Hướng dẫn chi tiết vận hành
```

---

## 7. Quy Tắc Cào Thân Thiện (Polite & Resilient Scraping)

1. **User-Agent Rotation**: Luân phiên Header User-Agent của các trình duyệt phổ biến.
2. **Request Rate Delay**: Nghỉ từ 0.5 giây đến 1.5 giây giữa các lượt tải trang để tránh quá tải Server.
3. **Exponential Backoff Retry**: Nếu gặp lỗi mạng hoặc HTTP 429/503, tự động thử lại tối đa 3 lần với khoảng chờ tăng dần (2s $\rightarrow$ 4s $\rightarrow$ 8s).
4. **Logging & Monitoring**: Hiển thị thanh tiến trình `tqdm` chuyên nghiệp kèm thông kê số lượng URL thành công / thất bại.

---

## 8. Hướng Dẫn Vận Hành Hệ Thống (Execution Workflow)

### Bước 1: Cài đặt thư viện phụ thuộc
```bash
pip install -r longchau_scraper/requirements.txt
```

### Bước 2: Chạy khám phá URL (Giai đoạn 1)
```bash
# Quét toàn bộ 26 chữ cái A-Z
python longchau_scraper/01_discover_urls.py

# Hoặc thử nghiệm trước với chữ cái A
python longchau_scraper/01_discover_urls.py --letter A
```

### Bước 3: Chạy cào dữ liệu Bronze (Giai đoạn 2)
```bash
# Cào toàn bộ danh sách URL trong queue
python longchau_scraper/02_scrape_bronze.py

# Hoặc chạy thử cào trước 10 sản phẩm
python longchau_scraper/02_scrape_bronze.py --limit 10
```

---

## 9. Định Hướng Xử Lý Tiếp Theo (Nối với Tầng Silver & Gold)

Sau khi hoàn thành cào dữ liệu Bronze:
1. **Chuyển tiếp sang Tầng Silver (`silver_processing`)**:
   - Trích xuất `ingredient` và `contraindication` phục vụ cho mô hình NER.
   - Chuẩn hóa tên đơn vị đo lường (mg, mcg, IU, g).
   - Đưa dữ liệu đã làm sạch vào bảng Apache Iceberg / Parquet.
2. **Chuyển tiếp sang Tầng Gold (`gold_export`)**:
   - Đưa thông tin hoạt chất & thuốc vào **Neo4j** (`(CommercialName)-[:IS_A]->(Drug)`).
   - Đưa nội dung mô tả & FAQ vào **Qdrant** phục vụ truy vấn Hybrid MRAG.
