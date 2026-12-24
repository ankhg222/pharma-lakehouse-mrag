# Bộ công cụ Fine-tune QLoRA + DPO cho Qwen2.5-3B (Chống lỗi False Reassurance)

Bộ này giúp bạn tinh chỉnh lại trọng số mô hình `Qwen2.5-3B-Instruct` trên **Google Colab miễn phí (GPU T4 16 GB)** rồi xuất ra file **GGUF (~1,9 GB)** đem về nạp vào **Ollama chạy 100% Local** trên card AMD RX 6550M (4 GB VRAM).

---

## Cấu trúc thư mục `finetune_dpo/`
1. `build_dpo_dataset.py` — Sinh tự động **1.200 cặp dữ liệu DPO** (`pharma_dpo_train.jsonl` & `pharma_dpo_val.jsonl`) từ kho Lakehouse + Dược thư Quốc gia 2022, cân bằng 3 nhóm:
   - **35% (420 cặp) Mixed-Entity Partial Abstention:** Hỏi trộn thuốc lạ + thuốc thật (kiểu `Zyrkamin + Warfarin`), phạt nặng câu *"không được liệt kê chống chỉ định"* (*False Reassurance*).
   - **25% (300 cặp) Pure OOD Abstention:** Hỏi thuần thuốc lạ kèm đoạn ngữ cảnh nhiễu.
   - **40% (480 cặp) Grounded Real QA:** Hỏi thuốc thật có đủ ngữ cảnh (chống lỗi từ chối nhầm *Over-refusal*).
2. `train_qwen25_3b_dpo_colab.ipynb` — Notebook chạy trực tiếp trên Google Colab (Unsloth + TRL `DPOTrainer`).
3. `Modelfile` — File cấu hình để nạp file `.gguf` sau khi train vào Ollama cục bộ.

---

## Hướng dẫn thực thi từng bước (Tổng thời gian chạy máy ~1 giờ)

### Bước 1: Kiểm tra dữ liệu đã sinh sẵn
File dữ liệu đã được sinh sẵn trong thư mục này:
- `pharma_dpo_train.jsonl` (1.080 cặp)
- `pharma_dpo_val.jsonl` (120 cặp)

*(Nếu muốn chỉnh sửa hoặc sinh lại sau khi cập nhật kho Lakehouse, chạy: `E:\TLCN\RAG\.venv\Scripts\python.exe E:\TLCN\RAG\finetune_dpo\build_dpo_dataset.py`)*

### Bước 2: Chạy huấn luyện trên Google Colab (Miễn phí)
1. Mở https://colab.research.google.com → chọn **Upload notebook** → tải file `train_qwen25_3b_dpo_colab.ipynb` lên.
2. Vào menu **Runtime → Change runtime type → chọn GPU `T4`** (16 GB VRAM).
3. Chạy lần lượt các cell từ trên xuống dưới:
   - Ở **Cell 2**, tải 2 file `pharma_dpo_train.jsonl` và `pharma_dpo_val.jsonl` lên.
   - Ở **Cell 4**, máy sẽ chạy **QLoRA + DPO** (khoảng **35–60 phút** trên T4).
   - Ở **Cell 5**, Colab tự chạy test thử ngay câu `Zyrkamin 500mg + Warfarin`, `Adora` và `Paracetamol` để bạn kiểm chứng trực tiếp.
   - Ở **Cell 6**, Colab tự nén mô hình sang file `pharma-qwen2.5-3b-dpo-Q4_K_M.gguf` (~1,9 GB). Tải file này về thư mục `E:\TLCN\RAG\finetune_dpo\`.

### Bước 3: Nạp vào Ollama Local và gắn vào Dify
Mở PowerShell tại thư mục `E:\TLCN\RAG\finetune_dpo\` và chạy đúng 1 lệnh:
```powershell
ollama create pharma-qwen2.5:3b -f Modelfile
```
Kiểm tra lại bằng:
```powershell
ollama list
```
Sau đó vào **Dify → Studio → Workflow → Node `LLM Local`**, đổi tên model từ `qwen2.5:3b` sang **`pharma-qwen2.5:3b`** rồi nhấn **Publish** là xong!
