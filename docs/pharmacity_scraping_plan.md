# Chiến Lược Cào Dữ Liệu Pharmacity (Pharmacity Scraping Plan)

Tài liệu này mô tả chiến lược kỹ thuật để thu thập thông tin thuốc từ `pharmacity.vn`. Chiến lược tuân thủ nghiêm ngặt **Kiến trúc Medallion (Bronze Layer)** và tích hợp chuẩn vào **Hệ thống MRAG Dược phẩm**.

---

## 1. Mục Tiêu & Dữ Liệu Mục Tiêu

**Mục tiêu:** Cào vét cạn danh mục "Thuốc" trên hệ thống Pharmacity.
**Vai trò trong MRAG:** Bổ sung Node `CommercialName` (Tên thương mại), quy cách đóng gói và mô tả thực tế, giúp giải quyết bài toán Entity Resolution (Panadol = Paracetamol) trong Neo4j.

### Dữ liệu cần bóc tách (Target Schema):
- **Định danh:** Tên sản phẩm, Mã SKU, Số đăng ký (nếu có).
- **Phân loại:** Thương hiệu, Nhà sản xuất, Nới sản xuất.
- **Thành phần:** Hoạt chất chính (Active Ingredient).
- **Y khoa:** Công dụng, Chống chỉ định, Tác dụng phụ, Liều dùng.

---

## 2. Kỹ Thuật Bóc Tách (Scraping Approach)

Pharmacity là một hệ thống thương mại điện tử hiện đại, thường xuyên cập nhật công nghệ Frontend (React/Next.js/Vue).
Khác với MSD Manuals (HTML tĩnh), ta **không nên dùng BeautifulSoup** để parse DOM vì class CSS sinh tự động và hay thay đổi.

### Cách tiếp cận đề xuất (API Interception / State Extraction):
1. **Tìm kiếm JSON State:** Có thể Pharmacity chứa script state (vd: `__NEXT_DATA__` hoặc biến toàn cục `window.__INITIAL_STATE__`) chứa toàn bộ JSON sạch của sản phẩm (giống hệt Long Châu).
2. **Sử dụng GraphQL/REST API:** Khi ấn tải thêm sản phẩm, web gọi API ngầm. Ta có thể chặn (intercept) tab Network (F12) để tìm Endpoint API và mô phỏng lại các request này để lấy trực tiếp dữ liệu cấu trúc (JSON).

**Ưu điểm:** Tốc độ cào cực nhanh, không gãy khi web đổi giao diện, dữ liệu lấy được đầy đủ 100%.

---

## 3. Quy Trình 2 Giai Đoạn (Two-Phase Pipeline)

### Giai đoạn 1: Lập bản đồ URL / Product IDs (`01_discover.py`)
- **Cách 1 (Sitemap):** Quét file `sitemap.xml` của Pharmacity, lọc lấy tất cả URL chứa `/thuoc/`.
- **Cách 2 (API Danh mục):** Gọi API lấy danh sách sản phẩm theo danh mục "Thuốc", lấy toàn bộ Mã SKU / URL.
- **Lưu trữ:** Tạo file `url_queue_pharmacity.json` với trạng thái `pending` (chuẩn bị cho Resume-safe).

### Giai đoạn 2: Cào chi tiết (Bronze Layer) (`02_scrape.py`)
- Đọc từng URL/SKU từ queue.
- Gửi HTTP Request (kèm Headers chống block), trích xuất JSON.
- Đóng gói dữ liệu nguyên bản kèm Metadata.
- Lưu xuống `bronze/pharmacity/` (Mỗi sản phẩm = 1 file `.json`).
- Cập nhật trạng thái URL thành `done`.

---

## 4. Metadata Tầng Bronze (Bronze Schema)

File lưu tại `bronze/pharmacity/{sku}.json` sẽ có cấu trúc chuẩn như sau:

```json
{
  "source_name": "Pharmacity",
  "trust_score": 0.75,
  "source_url": "https://www.pharmacity.vn/thuoc-abc.html",
  "ingestion_timestamp": "2026-09-05T...",
  "file_hash": "sha256...",
  "raw_data": {
     // Toàn bộ cục JSON lấy từ API/State của Pharmacity nhét vào đây
     "sku": "12345",
     "name": "Panadol Extra",
     "brand": "GSK",
     ...
  }
}
```

---

## 5. Chiến Lược Cào Lịch Sự (Polite Scraping)

Vì Pharmacity là web bán hàng lớn, hệ thống bảo mật chống cào (WAF) rất mạnh.
- **User-Agent:** Xoay vòng (Rotate) các User-Agent chuẩn của trình duyệt thật.
- **Delay:** Bắt buộc nghỉ ngẫu nhiên **3 - 7 giây** giữa các request.
- **Exponential Backoff:** Nếu gặp lỗi HTTP 403 (Forbidden) hoặc 429 (Too Many Requests), tự động dừng 1 phút rồi thử lại.
- **Proxy (Dự phòng):** Nếu bị block IP liên tục, tính đến phương án tích hợp Proxy xoay vòng.

---

## 6. Hướng Tích Hợp (Silver & Gold)

Sau khi có dữ liệu Bronze:
- **Silver:** Map trường "Thành phần" ra thành Active Ingredient. Làm sạch các thẻ HTML thừa trong mô tả.
- **Gold (Neo4j):** Tạo node `(:CommercialName {name: "Panadol Extra"})-[:IS_A]->(:Drug {name: "Paracetamol"})`.
- **Gold (Qdrant):** Index các đoạn mô tả (ví dụ: cách sử dụng phổ thông) để làm context cho AI.
