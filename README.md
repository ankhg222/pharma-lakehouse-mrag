# Pharma Data Lakehouse & Multimodal RAG

**Tiểu luận Chuyên ngành — Khoa Công nghệ Thông tin, Trường Đại học Sư phạm Kỹ thuật TP. HCM (HCMUTE)**  
**Đề tài:** *Xây dựng Data Lakehouse cho hệ thống Multimodal RAG phục vụ truy vấn thông tin dược phẩm*  
**Nhóm thực hiện (Nhóm 2):** Nguyễn Phước Khang (23110236) · Đoàn Quang Khôi (23110244)  
**Giảng viên hướng dẫn:** ThS. Trần Trọng Bình

---

## 1. Tổng quan Kiến trúc

Hệ thống tổ chức dữ liệu dược phẩm đa nguồn (Dược thư Quốc gia Việt Nam 2022 gồm 1.828 trang PDF scan và 16.316 bản ghi JSON từ MSD Manuals, Long Châu, Pharmacity, Thuốc Biệt Dược) theo kiến trúc **Data Lakehouse 3 tầng (Medallion)** kết hợp **Multimodal RAG**:

1. **Data Lakehouse (MinIO + Apache Parquet):**
   - **Bronze:** Lưu trữ nguyên bản JSON và PDF gốc kèm siêu dữ liệu định danh nguồn.
   - **Silver:** Làm sạch HTML, chia đoạn ngữ nghĩa (`202.910` đoạn, nén `75,78×` từ `6.504,69 MB` xuống `85,84 MB`), tách cột trang Dược thư bằng thuật toán chiếu đứng **VPP**, phân đoạn ảnh và khôi phục **55 bảng biểu khó** bằng **LlamaParse v2 (VLM agentic)**.
   - **Gold:** Đóng gói dữ liệu vector, đồ thị tri thức và chỉ mục vùng ảnh (Bounding Box).
2. **Tầng phục vụ (Serving Layer):**
   - **Qdrant:** Truy xuất lai **BM25 + Dense BGE-M3 (1.024D)** qua **Routed Adaptive Hybrid (RRF + ACAF)**.
   - **Neo4j:** Đồ thị tri thức 2 tầng (`46` hoạt chất trọng điểm, `20` nhóm bệnh lý, `1.335` cạnh) hỗ trợ suy luận chống chỉ định/tương tác và truy ngược trực tiếp về `chunk_id` / trang nguồn.
   - **Inverted Index + MinIO:** Tra cứu ảnh trang Dược thư gốc và tự động khoanh đỏ vùng đối chiếu (Bounding Box).
3. **Tầng ứng dụng (Dify, LLM & DSPy):**
   - **FastAPI Gateway** ([src/api/api_gateway.py](src/api/api_gateway.py)) cung cấp OpenAPI Tool cho **Dify**.
   - **DSPy Few-shot Router** chạy theo cơ chế tầng dự phòng (*Cascading Fallback*): Regex xử lý câu có dấu trong `0,02 ms`, tự động chuyển sang DSPy Few-shot (`k=5`) để cứu câu hỏi tiếng Việt bỏ dấu/tự nhiên (`20% → 100%`).

---

### Hình ảnh Hệ thống

#### Kiến trúc tổng thể Data Lakehouse & Multimodal RAG
![Kiến trúc tổng thể Data Lakehouse và Multimodal RAG](docs/images/kien_truc_tong_the.png)

#### Đồ thị tri thức 2 tầng trên Neo4j (Tầng lâm sàng ↔ Tầng nguồn gốc dữ liệu)
![Đồ thị tri thức 2 tầng Neo4j cho hoạt chất Paracetamol](docs/images/neo4j_two_layer_graph.png)

#### Luồng Chatflow 100% Local trên Dify (FastAPI Gateway + CRAG Guardrail + Ollama `qwen2.5:3b`)
![Luồng Chatflow 100% Local trên Dify](docs/images/dify_local_chatflow.png)

---

## 2. Cấu trúc Thư mục

```text
.
├── src/
│   ├── lakehouse/                          # 1. Tầng ETL Data Lakehouse (Bronze -> Silver -> Gold)
│   │   ├── upload_to_minio.py              # Nạp tài liệu gốc tầng Bronze lên MinIO
│   │   ├── silver_pipeline.py              # Làm sạch HTML & Semantic Chunking -> Silver Parquet
│   │   ├── upgrade_silver_llamaparse_55.py # Khôi phục 55 bảng Dược thư khó bằng LlamaParse v2
│   │   └── gold_text_pipeline.py           # Mã hóa BGE-M3 (1.024D) & nạp Qdrant tầng Gold
│   ├── graph/                              # 2. Đồ thị tri thức 2 tầng Neo4j (Tầng 1 + Tầng 2)
│   │   ├── sync_multimodal_to_neo4j.py     # Đồ thị neo ngữ cảnh tài liệu tầng 1 (Neo4j)
│   │   ├── sync_knowledge_graph_layer2.py  # Đồ thị tri thức y khoa tầng 2 (Neo4j)
│   │   ├── sync_qdrant_to_neo4j.py         # Đồng bộ liên kết Qdrant <-> Neo4j
│   │   └── audit_all_edges.py              # Kiểm định cạnh đồ thị Neo4j
│   ├── image/                              # 3. Luồng Hình ảnh (PDF -> Làm sạch -> VPP/Surya -> Gold BBox -> Dify)
│   │   ├── pdf_to_images.py                # Tách 2 tập PDF Dược thư thành 1.828 ảnh trang PNG
│   │   ├── preprocess_page.py              # Tẩy watermark đỏ HSV, chuẩn hóa nền 255 & phục hồi nét chữ
│   │   ├── split_columns_vpp.py            # Tách 2 cột Dược thư bằng Vertical Projection Profile (VPP)
│   │   ├── run_surya_layout.py             # Chạy thử Surya Layout phát hiện bố cục trên 1 trang mẫu
│   │   ├── batch_surya_segmentation.py     # Chạy batch Surya cắt 6.730 vùng ảnh kèm tọa độ BBox
│   │   ├── migrate_images.py               # Chuẩn hóa & quản lý bảng con trỏ ảnh tầng Silver
│   │   ├── build_multimodal_image_index.py # Dựng Chỉ mục ngược BBox, TOC, OOV tầng Gold
│   │   ├── page_stitcher.py                # Ghép trang & vùng cắt Dược thư liền mạch
│   │   └── page_annotator.py               # Khoanh đỏ Bounding Box trên trang Dược thư gốc
│   ├── api/                                # 4. API Gateway & Tích hợp Dify
│   │   ├── api_gateway.py                  # FastAPI Gateway (Text, Graph, Image, Hybrid-All, DSPy)
│   │   └── dify_tool_schema.json           # OpenAPI Tool Schema cho Dify
│   ├── dspy_module/                        # 5. Module DSPy (Signature, Few-shot & Live Demo)
│   │   ├── dspy_pharma_rag.py              # Signature, BootstrapFewShot, Metric F = 0.5C + 0.5D
│   │   └── demo_dspy_live.py               # Kịch bản Live Demo 3 bước (Trước vs. Sau DSPy)
│   ├── evaluation/                         # 6. Thực nghiệm & Đối chuẩn SOTA / LlamaIndex
│   │   ├── eval_sota_models_adaptive.py    # Routed Adaptive Hybrid (RRF + ACAF, nDCG = 0,8685)
│   │   ├── eval_sota_models_non_lakehouse.py # Đối chứng Ablation không có Lakehouse
│   │   ├── eval_graphrag.py                # Đánh giá đồ thị tri thức Neo4j 2 tầng
│   │   ├── eval_image_retrieval_real_v3.py # Đánh giá truy xuất ảnh 348 câu (Page/Crop Hit@5)
│   │   ├── eval_dspy_full_200.py           # Đánh giá DSPy Router (200 câu) & RAG (50 câu Test)
│   │   ├── eval_llamaindex_200_fair.py     # Đối chuẩn công bằng 200 câu với LlamaIndex
│   │   ├── eval_llamaindex_evaluators.py   # Chấm chéo Faithfulness/Relevancy bằng LLM-Judge
│   │   └── benchmark_lakehouse_io.py       # Đo đạc hiệu năng lưu trữ & I/O tầng Lakehouse
│   └── scrapers/                           # Thu thập dữ liệu MSD Manuals & Pharmacity
├── unified_eval/                           # Bộ đánh giá hợp nhất 1 file (548 bản ghi)
│   ├── unified_benchmark.jsonl             # 200 câu văn bản/đồ thị + 348 truy vấn ảnh 3 mức
│   ├── unified_loader.py                   # Bộ nạp dữ liệu thống nhất theo track/group
│   └── verify_unified_parity.py            # Kiểm chứng tương đương 100% với bộ đánh giá tách rời
├── image_pipeline/                         # Dữ liệu đầu ra tách cột VPP (3.609 vùng) & ảnh khoanh đỏ BBox
├── surya_layout/                           # Dữ liệu đầu ra Surya Layout (6.730 vùng cắt & metadata BBox)
├── image_preprocessing_pipeline/           # Ảnh minh họa 3 bước tẩy watermark & làm sạch trang scan
├── notebooks/                              # Colab/Kaggle notebooks (OCR, Surya, BGE-M3)
├── data/                                   # Dữ liệu đánh giá, DSPy compiled JSON & log thực nghiệm
├── docs/                                   # Tài liệu kiến trúc, hướng dẫn Dify & ghi chú kỹ thuật
├── docker-compose.yml                      # Triển khai Qdrant, Neo4j, MinIO
└── requirements.txt                        # Danh mục thư viện Python
```

---

## 3. Kết quả Thực nghiệm Chính

Tất cả số liệu đều đo trực tiếp trên bộ đánh giá hợp nhất [unified_eval/unified_benchmark.jsonl](unified_eval/unified_benchmark.jsonl) (**548 bản ghi**):

| Hạng mục đánh giá | Phương pháp / Mô hình | Kết quả chính | Log / Script |
| :--- | :--- | :--- | :--- |
| **Truy xuất văn bản (200 câu)** | Routed Adaptive Hybrid (lõi tự xây) | **nDCG@10 = 0,8685**, Hit@10 = **99,5%** | [eval_sota_models_adaptive.py](src/evaluation/eval_sota_models_adaptive.py) |
| **Đối chứng Lakehouse (Ablation)** | Không Lakehouse → Có Lakehouse | nDCG@10 **+16,3%** (`0,7466 → 0,8685`), độ trễ **−47,7%** | [eval_sota_models_non_lakehouse.py](src/evaluation/eval_sota_models_non_lakehouse.py) |
| **Đồ thị tri thức Neo4j 2 tầng** | Suy luận & truy vết nguồn (200 câu) | Độ phủ **97,5%**, truy vết nguồn **99,0%** (`198/200`) | [eval_graphrag.py](src/evaluation/eval_graphrag.py) |
| **Truy xuất hình ảnh (348 câu)** | Chỉ mục ngược BBox (6.730 vùng ảnh) | **Page Hit@5 = 99,71%**, **Crop Hit@5 = 75,57%** | [eval_image_retrieval_real_v3.py](src/evaluation/eval_image_retrieval_real_v3.py) |
| **Khôi phục 55 bảng Dược thư khó** | OCR cũ → **LlamaParse v2 (agentic)** | Giữ cấu trúc bảng: **0/55 → 53/55 (96,4%)**, **578** dòng sạch | [llamaparse_55_tables_results.json](data/llamaparse_55_tables_results.json) |
| **Định tuyến câu bỏ dấu (DSPy)** | Regex → **DSPy Few-shot (`k=5`)** | Độ chính xác: **20% → 100%** (`50/50` câu bỏ dấu) | [dspy_full_router_200.json](data/dspy_full_router_200.json) |
| **Đối chuẩn công bằng LlamaIndex** | QueryFusion RRF vs. Lõi tự xây (200 câu) | Lõi tự xây vượt **+5,68% nDCG@10** (`0,8685` vs. `0,8218`), nhanh hơn **39,5%** | [llamaindex_baseline_200.json](data/llamaindex_baseline_200.json) |

---

![Biểu đồ đối chuẩn công bằng 200 câu giữa lõi tự xây và LlamaIndex](docs/images/bieu_do_llamaindex_200_fair.png)

---

## 4. Hướng dẫn Khởi chạy Nhanh

### 4.1. Khởi động hạ tầng (Qdrant, Neo4j, MinIO)
```bash
docker compose up -d
```

### 4.2. Cài đặt môi trường & chạy FastAPI Gateway (cổng 8001)
```bash
pip install -r requirements.txt
uvicorn src.api.api_gateway:app --host 0.0.0.0 --port 8001
```
Kiểm tra trạng thái các tầng DB tại `http://localhost:8001/health` hoặc tài liệu Swagger tại `http://localhost:8001/docs`.  
Xem thêm hướng dẫn kết nối giao diện chatbot Dify tại [docs/notes/HUONG_DAN_MO_CHATBOT_DIFY.md](docs/notes/HUONG_DAN_MO_CHATBOT_DIFY.md) và **hướng dẫn đóng gói dữ liệu lên Google Drive & cài đặt trên máy mới** tại [docs/HUONG_DAN_DONG_GOI_VA_CAI_DAT_MAY_MOI.md](docs/HUONG_DAN_DONG_GOI_VA_CAI_DAT_MAY_MOI.md).

### 4.3. Chạy lại các thực nghiệm chính
```bash
# Kiểm chứng bộ đánh giá hợp nhất 548 câu
python unified_eval/verify_unified_parity.py

# Demo trực tiếp 3 bước DSPy (Trước vs. Sau DSPy trên Gateway 8001)
python src/dspy_module/demo_dspy_live.py

# Đối chuẩn công bằng 200 câu với LlamaIndex (chuẩn + bỏ dấu)
python src/evaluation/eval_llamaindex_200_fair.py
```

> **Lưu ý bảo mật:** API key cho LlamaParse (`LLAMA_CLOUD_API_KEY`) được nạp từ tệp `.env` cục bộ (đã loại trừ trong `.gitignore`), không lưu cứng trong mã nguồn.
