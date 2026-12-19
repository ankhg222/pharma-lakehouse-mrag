# HƯỚNG DẪN THỰC THI PIPELINE MRAG - Dược thư Quốc gia & Dược lý học

## Cấu trúc thư mục

```
New folder/
├── data/
│   ├── DUOC LY HOC 2007 - DAI HOC Y HA NOI.pdf
│   ├── Duoc-thu-quoc-gia-viet-nam-2022-quyen-1-trungtamthuoc.pdf
│   ├── Duoc-thu-quoc-gia-viet-nam-2022-quyen-2-trungtamthuoc.pdf
│   ├── page_images/          ← sinh ra ở bước 1 (2,255+ ảnh PNG)
│   ├── pages_metadata.json   ← sinh ra ở bước 1 (metadata ảnh)
│   ├── ocr_results.json      ← sinh ra ở bước 2 (kết quả OCR cache)
│   ├── train.jsonl           ← sinh ra ở bước 2 (80% dataset)
│   ├── val.jsonl             ← sinh ra ở bước 2 (10% dataset)
│   └── test.jsonl            ← sinh ra ở bước 2 (10% dataset)
├── models/
│   └── colpali-duocthu-finetuned/  ← tải từ Colab về (bước 3)
├── requirements.txt
├── step1_pdf_to_images.py          ← Chuyển PDF sang ảnh (có cơ chế chạy nối tiếp)
├── step2_ocr_colab.ipynb           ← Run trên Colab (Hybrid OCR: Text Layer + GPU EasyOCR)
├── step2_build_dataset_final.py    ← Run local (nếu không dùng Colab ở bước 2)
├── step3_finetune_colab.ipynb      ← Fine-tune ColPali v1.2 trên Colab GPU T4
├── step4_index_and_evaluate.py     ← Index Qdrant & Đánh giá Recall@5, nDCG@5
└── step5_rag_anything.py           ← So sánh với RAG-Anything pipeline
```

---

## BƯỚC 0: Cài đặt môi trường local

```powershell
cd "e:\TLCN\New folder"
pip install -r requirements.txt
```

> **Lưu ý PyTorch**: Nếu máy local có GPU NVIDIA:
> ```powershell
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> ```

---

## BƯỚC 1: PDF → Ảnh PNG (Chạy nối tiếp & Khử trang trắng siêu tốc)

Quét tự động tất cả file `.pdf` trong thư mục `data/`:

```powershell
python step1_pdf_to_images.py
```

**Tính năng nổi bật:**
- **Chạy nối tiếp (Incremental)**: Khi thêm PDF mới vào `data/`, chỉ render các trang mới, bỏ qua toàn bộ trang đã render trước đó.
- **Lọc trang trắng (Histogram)**: Tự động loại bỏ các trang trắng (>98% white pixels) và lưu vào `skip_pages.txt`.

**Output:**
- `data/page_images/*.png` (2,255+ file ảnh)
- `data/pages_metadata.json`
- `data/skip_pages.txt`

---

## BƯỚC 2: OCR & Tạo Dataset (Train/Val/Test JSONL)

### Lựa chọn A: Trực tiếp trên Google Colab (`step2_ocr_colab.ipynb`) - KHUYÊN DÙNG
1. Upload thư mục `data/` lên Google Drive tại `MyDrive/TLCN/data/`.
2. Mở [Google Colab](https://colab.research.google.com/), chọn **T4 GPU**.
3. Upload và chạy [`step2_ocr_colab.ipynb`](file:///e:/TLCN/New%20folder/step2_ocr_colab.ipynb):
   - **Hybrid OCR**: Ưu tiên đọc Text Layer có sẵn trong PDF gốc (0.01s/trang). Chỉ fallback sang EasyOCR GPU với trang scan.
   - **Tự động lưu Checkpoint**: Lưu kết quả OCR vào `ocr_results.json` trên Drive cứ 5 trang một lần.
   - Tự động tạo `train.jsonl`, `val.jsonl`, `test.jsonl`.

### Lựa chọn B: Chạy tại Local (`step2_build_dataset_final.py`)
```powershell
python step2_build_dataset_final.py
```

---

## BƯỚC 3: Fine-tune ColPali v1.2 trên Google Colab GPU T4

1. Đảm bảo dữ liệu trên Drive đã có: `page_images/`, `train.jsonl`, `val.jsonl`, `test.jsonl`.
2. Mở file [`step3_finetune_colab.ipynb`](file:///e:/TLCN/New%20folder/step3_finetune_colab.ipynb) trên Colab (Bật **T4 GPU**).
3. Chạy các cell:
   - Load model `vidore/colpali-v1.2` và cấu hình LoRA (`r=16`, `alpha=32`).
   - Sử dụng chuẩn `ColPaliProcessor` & Late Interaction Loss (`score_multi_vector`).
   - Gradient Accumulation (`GRAD_ACCUM = 4`) chống tràn VRAM.
4. Tải thư mục model đã lưu từ Drive  về máy local:
   `e:\TLCN\New folder\models\colpali-duocthu-finetuned\`

---

## BƯỚC 4: Index vào Qdrant Vector DB & Đánh giá Metrics

### 4.1. Khởi động Qdrant (Docker)
```powershell
docker run -d -p 6333:6333 -p 6334:6334 `
  -v "${PWD}/qdrant_storage:/qdrant/storage" `
  qdrant/qdrant
```

### 4.2. Index & Đánh giá Model Fine-tuned
```powershell
python step4_index_and_evaluate.py --model finetuned
```

### 4.3. Index & Đánh giá ColPali Baseline (Gốc)
```powershell
python step4_index_and_evaluate.py --model baseline
```

**Output:** `data/eval_results_finetuned.json` và `data/eval_results_baseline.json`

---

## BƯỚC 5: So sánh với RAG-Anything Pipeline

### 5.1. Index PDF vào RAG-Anything
```powershell
python step5_rag_anything.py --action index
```

### 5.2. Chạy đánh giá trên cùng tập test.jsonl
```powershell
python step5_rag_anything.py --action evaluate
```

### 5.3. In bảng so sánh 3 hệ thống
```powershell
python step5_rag_anything.py --action compare
```

**Bảng kết quả mẫu:**
```
======================================================================
📊 BẢNG SO SÁNH CUỐI CÙNG
======================================================================
Model                      Recall@5    nDCG@5  Latency P50
----------------------------------------------------------------------
  ColPali Fine-tuned         85.40%    74.20%       42.1 ms
  ColPali Baseline           68.10%    55.80%       40.5 ms
  RAG-Anything               61.00%       N/A      820.5 ms
======================================================================
```

---

## Xử lý lỗi thường gặp

| Lỗi | Nguyên nhân & Giải pháp |
|-----|-------------------------|
| `DeprecationWarning: getdata` | Đã tối ưu bằng `img.histogram()`, không bị chậm |
| `CUDA out of memory` | Giảm `BATCH_SIZE = 4` hoặc tăng `GRAD_ACCUM` |
| Qdrant connection refused | Kiểm tra Docker Desktop đã bật và chạy container qdrant |
| Colab Disconnect | Checkpoint lưu 5 trang/lần giúp chạy tiếp không mất dữ liệu |
