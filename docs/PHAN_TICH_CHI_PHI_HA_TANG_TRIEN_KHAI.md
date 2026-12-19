# Phân tích Định cỡ Tài nguyên và Chi phí Hạ tầng Triển khai (TCO)

**Hệ thống:** Data Lakehouse + Multimodal RAG phục vụ truy vấn thông tin dược phẩm  
**Mã nguồn tái lập:** [`src/evaluation/infra_cost_estimator.py`](../src/evaluation/infra_cost_estimator.py)  
**Dữ liệu đo thực tế:** [`data/infra_cost_analysis.json`](../data/infra_cost_analysis.json)

---

## 1. Mục tiêu và Phương pháp Tính toán

Trong môi trường thực nghiệm đồ án (Bảng 5.1 báo cáo), hệ thống nguyên mẫu (*prototype*) được vận hành trên máy tính cá nhân (`AMD Ryzen 5 7535HS, 16 GB RAM DDR5, AMD Radeon RX 6550M 4 GB`). Để đánh giá tính khả thi khi đưa vào triển khai thực tế tại cơ sở y tế (độc lập với cấu hình máy phát triển), tài liệu này thực hiện:

1. **Đo dấu chân tài nguyên thực tế** trên hệ thống Docker đang chạy (`docker stats --no-stream`) và dung lượng ổ đĩa thực tế của các tầng dữ liệu.
2. **Định lượng mức tiết kiệm tài nguyên** nhờ kiến trúc Data Lakehouse (Medallion Bronze → Silver → Gold).
3. **Đề xuất cấu hình hạ tầng sản xuất** và so sánh **Tổng chi phí sở hữu (TCO)** cho **3 quy mô sử dụng** × **3 mô hình triển khai** (*On-Premise 100% Local*, *Hybrid*, *Full Cloud Managed*).

### Công thức tính toán cốt lõi
- **Bộ nhớ RAM chỉ mục HNSW trên Qdrant:**
  $$\text{RAM}_{\text{HNSW}} = N_{\text{chunks}} \times d \times b_{\text{type}} \times 1{,}5$$
  trong đó $d = 1.024$ (BGE-M3), $b_{\text{type}} = 4\text{ byte}$ (FP32) hoặc $1\text{ byte}$ (lượng tử hóa `int8`), hệ số $1{,}5$ là phần phụ trội đồ thị HNSW.
- **Chi phí token LLM Cloud hàng tháng:**
  - Trung bình mỗi lượt hỏi–đáp tiêu thụ `2.000` input tokens + `450` output tokens.
  - Cộng thêm `15%` lượt câu hỏi bỏ dấu/tự nhiên kích hoạt nhánh dự phòng DSPy Router (`350` input tokens + `40` output tokens).
  - Đơn giá tham chiếu phân khúc mô hình nhanh (Gemini Flash-Lite / GPT-4o-mini): `0,10 USD / 1M` input tokens và `0,40 USD / 1M` output tokens (tỷ giá `25.500 VNĐ/USD`).
- **Khấu hao & vận hành On-Premise:** Khấu hao thiết bị (CapEx) trong `36` tháng; chi phí điện tính theo công suất trung bình ở mức `3.000 VNĐ/kWh` cộng chi phí bảo trì định kỳ.
- **Điểm hòa vốn (Break-even Month):**
  $$T_{\text{hoà vốn}} = \frac{\text{CapEx}_{\text{On-Premise}}}{\text{OpEx}_{\text{Cloud/tháng}} - \text{OpEx}_{\text{On-Premise/tháng}}}$$

---

## 2. Dấu chân Tài nguyên Đo thực tế trên Hệ thống

### 2.1. Mức tiêu thụ RAM thực tế của cụm Docker (17 containers, trạng thái ổn định)

| Nhóm dịch vụ | Container tiêu biểu | RAM đo thực tế (MB) | Tỷ trọng |
| :--- | :--- | :---: | :---: |
| **Lõi RAG (3 dịch vụ chính)** | `mrag-neo4j` (`473,8 MB`), `mrag-qdrant` (`138,9 MB`), `mrag-minio` (`81,9 MB`) | **694,6 MB** | **22,9%** |
| **Hệ sinh thái Dify (14 dịch vụ)** | `docker-api-1` (`500,7 MB`), `worker_beat` (`497,5 MB`), `worker` (`495,4 MB`), `websocket` (`480,0 MB`), `web` (`88,0 MB`), Postgres, Redis, Sandbox... | **2.335,4 MB** | **77,1%** |
| **Tổng cộng toàn cụm Docker** | **17 containers** | **3.030,0 MB (~3,03 GB)** | **100%** |

> **Nhận xét:** Lõi lưu trữ và truy xuất của đồ án (`Qdrant + Neo4j + MinIO`) chỉ tiêu thụ **`694,6 MB` RAM** nhờ cơ chế ánh xạ bộ nhớ đĩa (`mmap`) của Qdrant và chỉ mục ngược BBox gọn nhẹ. Phần lớn RAM cụm container thuộc về nền tảng giao diện và điều phối Dify (`2,34 GB`). Khi nạp thêm mô hình nhúng `bge-m3-med-vi` (`~2,2 GB`) và Ollama `qwen2.5:3b` (`~2,5 GB`), toàn bộ hệ thống chạy cục bộ nằm gọn trong ngưỡng `8–10 GB` RAM khả dụng.

### 2.2. Dung lượng ổ đĩa runtime thực tế (`9,51 GB`)

| Thành phần lưu trữ | Thư mục thực tế | Dung lượng đo được |
| :--- | :--- | :---: |
| Cơ sở dữ liệu vector Qdrant (`250.573` vectors) | `docker_volumes/qdrant_data/` | `2.127,6 MB` |
| Mô hình nhúng BGE-M3 cục bộ | `bge-m3-med-vi/` | `2.181,9 MB` |
| Kho ảnh sạch VPP (`3.609`) & Surya crops (`6.730`) | `image_pipeline/` + `surya_layout/` | `1.583,1 MB` |
| Cơ sở dữ liệu đồ thị Neo4j 2 tầng | `docker_volumes/neo4j_data/` | `1.195,4 MB` |
| Kho đối tượng MinIO | `docker_volumes/minio_data/` | `1.000,4 MB` |
| Dữ liệu tầng Silver Parquet & Gold Inverted Index | `data/silver/` + `data/gold/` | `~1.420 MB` |
| **Tổng dung lượng runtime triển khai** | — | **`9,51 GB`** |

---

## 3. Hiệu quả Tiết kiệm Hạ tầng nhờ Kiến trúc Data Lakehouse

| Chỉ tiêu tài nguyên | Không dùng Lakehouse (Baseline thô) | Có Data Lakehouse (Đề xuất) | Mức tiết kiệm |
| :--- | :---: | :---: | :---: |
| Dung lượng văn bản trên đĩa | `6.504,69 MB` (`16.316` JSON) | **`85,84 MB`** (`41` Parquet Snappy) | **Giảm `98,68%` (nén `75,78×`)** |
| Số đoạn văn bản lập chỉ mục | `398.865` đoạn | **`202.910` đoạn** | **Giảm `49,1%` số vector** |
| RAM Qdrant HNSW (FP32) | `2,28 GB` | **`1,16 GB`** | **Giảm `49,1%` RAM** |
| RAM Qdrant HNSW (nếu bật `int8`) | `0,57 GB` | **`0,29 GB`** | **Giảm `87,3%` so với FP32 thô** |

---

## 4. Đề xuất Hạ tầng Triển khai Thực tế và So sánh Chi phí (TCO)

### 4.1. Cấp 1 — Phòng khám / Nhà thuốc nhỏ (`500` câu/ngày · `15.000` câu/tháng · `≤ 5` người dùng đồng thời)
- **Phí LLM Cloud ước tính:** `$5,81 / tháng` (~`148.000 VNĐ/tháng`).

| Mô hình triển khai | Cấu hình đề xuất | CapEx (đầu tư) | OpEx / tháng | TCO 1 năm | TCO 3 năm | Chi phí / 1.000 câu |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A. On-Premise 100% Local** | Workstation `8C/16T`, `32 GB` DDR5, `1 TB` NVMe, **RTX 3060 12 GB** *(chạy `qwen2.5:7b` ~2–3s/câu)* | `26,00 tr` | `0,49 tr` | `31,93 tr` | **`43,80 tr`** | `81.108 VNĐ` |
| **B. Hybrid (DB Local + Cloud LLM)** | Mini-Server `6C/12T`, `32 GB` RAM, `512 GB` NVMe *(không GPU)* + Cloud API | `15,50 tr` | `0,37 tr` | `19,92 tr` | **`28,76 tr`** | `53.261 VNĐ` |
| **C. Full Cloud Managed** | VM `8 vCPU / 32 GB` + Qdrant Cloud 2 GB + Neo4j Aura Pro + S3 (`$195,8/tháng`) | `0 tr` | `4,99 tr` | `59,92 tr` | **`179,75 tr`** | `332.877 VNĐ` |

- **Điểm hòa vốn On-Premise so với Full Cloud:** sau **`~5,8 tháng`** vận hành.

---

### 4.2. Cấp 2 — Bệnh viện tuyến quận / Chuỗi nhà thuốc vừa (`5.000` câu/ngày · `150.000` câu/tháng · `~30` người dùng đồng thời)
- **Phí LLM Cloud ước tính:** `$58,15 / tháng` (~`1,48 triệu VNĐ/tháng`).

| Mô hình triển khai | Cấu hình đề xuất | CapEx (đầu tư) | OpEx / tháng | TCO 1 năm | TCO 3 năm | Chi phí / 1.000 câu |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A. On-Premise 100% Local** | Rack Server `16C/32T`, `64 GB` RAM ECC, `2 TB` NVMe RAID-1, **RTX 4090 24 GB** *(vLLM `qwen2.5:14b`)* | `92,00 tr` | `1,60 tr` | `111,26 tr` | **`149,77 tr`** | `27.736 VNĐ` |
| **B. Hybrid (DB Local + Cloud LLM)** | Server `12C/24T`, `64 GB` RAM ECC, `1 TB` NVMe *(không GPU)* + Cloud API | `42,00 tr` | `2,18 tr` | `68,21 tr` | **`120,64 tr`** | `22.341 VNĐ` |
| **C. Full Cloud Managed** | VM `16 vCPU / 64 GB` + Qdrant Cloud 8 GB + Neo4j Aura 8 GB + S3 (`$558,1/tháng`) | `0 tr` | `14,23 tr` | `170,79 tr` | **`512,38 tr`** | `94.886 VNĐ` |

- **Điểm hòa vốn On-Premise so với Full Cloud:** sau **`~7,3 tháng`** vận hành.

---

### 4.3. Cấp 3 — Hệ thống Bệnh viện đa khoa / Chuỗi lớn (`20.000` câu/ngày · `600.000` câu/tháng · `~100` người dùng đồng thời)
- **Phí LLM Cloud ước tính:** `$232,59 / tháng` (~`5,93 triệu VNĐ/tháng`).

| Mô hình triển khai | Cấu hình đề xuất | CapEx (đầu tư) | OpEx / tháng | TCO 1 năm | TCO 3 năm | Chi phí / 1.000 câu |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A. On-Premise 100% Local** | Dual-CPU Server `32C/64T`, `128 GB` ECC, `4 TB` NVMe RAID-10, **2× GPU L40S 48 GB** *(vLLM `qwen2.5:32b/72b` + Redis Cache)* | `360,00 tr` | `5,05 tr` | `420,62 tr` | **`541,87 tr`** | `25.087 VNĐ` |
| **B. Hybrid (DB Local + Cloud LLM)** | Cụm 2 Server `16C/32T`, `64 GB` ECC (HA, không GPU) + Cloud API | `110,00 tr` | `8,08 tr` | `206,95 tr` | **`400,85 tr`** | `18.558 VNĐ` |
| **C. Full Cloud Managed** | Managed K8s (`2× 16 vCPU/64 GB`) + Qdrant Cloud HA + Neo4j Aura HA + S3 (`$1.372,6/tháng`) | `0 tr` | `35,00 tr` | `420,01 tr` | **`1.260,04 tr`** | `58.335 VNĐ` |

- **Điểm hòa vốn On-Premise so với Full Cloud:** sau **`~12,0 tháng`** vận hành (tiết kiệm hơn **`718 triệu VNĐ`** trong chu kỳ 3 năm).

---

## 5. Khuyến nghị Lựa chọn Mô hình Triển khai

1. **Ưu tiên Bảo mật Y khoa tuyệt đối (Bệnh viện, đơn vị có dữ liệu bệnh án nội bộ):** Chọn **Phương án A (On-Premise 100% Local)**. Không gửi bất kỳ truy vấn nào ra Internet, chi phí vận hành hàng tháng cực thấp và hòa vốn chỉ sau **6–12 tháng** so với thuê Cloud.
2. **Ưu tiên Tối ưu Chi phí & Tốc độ phản hồi (Nhà thuốc, cổng tra cứu dược phẩm công khai không chứa hồ sơ bệnh nhân):** Chọn **Phương án B (Hybrid — DB Local + Cloud LLM API)**. Đây là phương án có **TCO 3 năm thấp nhất ở cả 3 quy mô** (`28,76 tr` / `120,64 tr` / `400,85 tr`) vì không cần đầu tư GPU đắt tiền, đồng thời vẫn làm chủ hoàn toàn kho dữ liệu Lakehouse, Qdrant, Neo4j và kho ảnh Dược thư tại chỗ.
3. **Giai đoạn thử nghiệm ngắn hạn (< 6 tháng) không muốn bỏ vốn đầu tư thiết bị ban đầu:** Chọn **Phương án C (Full Cloud Managed)** để triển khai nhanh (`CapEx = 0`), sau đó chuyển về On-Premise hoặc Hybrid khi lưu lượng ổn định.

---

## 6. Lệnh chạy lại và tùy biến tham số

```powershell
cd E:\TLCN\RAG

# Chạy mặc định (tự động đo live docker stats nếu Docker đang bật)
.venv\Scripts\python.exe src\evaluation\infra_cost_estimator.py

# Tùy biến tỷ giá USD/VND hoặc đơn giá điện
.venv\Scripts\python.exe src\evaluation\infra_cost_estimator.py --usd-vnd 26000 --elec-vnd 3200
```
