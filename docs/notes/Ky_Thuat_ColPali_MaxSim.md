# GIẢI THÍCH KỸ THUẬT COLPALI & CƠ CHẾ MAXSIM (DỄ HIỂU NHẤT CHO ĐỒ ÁN)

> **Mục tiêu tài liệu:** Giúp bạn hiểu tường tận từ bản chất đến toán học của **ColPali** và **MaxSim**, lý do tại sao nó được coi là bước đột phá số 1 (SOTA) trong việc tìm kiếm tài liệu dạng ảnh (PDF, bảng biểu, sơ đồ y khoa), và cách trình bày tự tin nhất trước hội đồng phản biện.

---

## 1. NGUYÊN NHÂN RA ĐỜI: TẠI SAO CÁCH CŨ (OCR) BỊ "BẦ́T LỰC"?

Trước khi có ColPali, mọi hệ thống RAG truyền thống đều phải đi qua "cửa ải" **OCR (Nhận dạng ký tự quang học)**:

```text
[Trang PDF / Ảnh chụp] 
        ↓ (Bước 1: OCR quét từ trái qua phải, trên xuống dưới)
[Đoạn văn bản thô (Text)]
        ↓ (Bước 2: Nén vào 1 Vector duy nhất bằng Embedding model)
[1 Vector duy nhất (1024 chiều)] 
```

### 2 điểm yếu chí mạng của cách cũ:
1. **OCR xé nát bảng biểu và sơ đồ:** 
   - OCR đọc tuần tự từng dòng. Khi gặp bảng liều lượng thuốc (gồm cột: *Tên thuốc*, *Cân nặng*, *Liều tiêm*), OCR đọc nhảy lung tung giữa các cột, biến một bảng khoa học thành một mớ văn bản lộn xộn mất hoàn toàn ngữ nghĩa.
2. **Nút thắt cổ chai (Information Bottleneck):**
   - Một trang sách Dược thư có hàng nghìn chữ, tiêu đề, bảng biểu và lưu ý. Bắt một mô hình ép toàn bộ trang giấy đó vào **1 vector duy nhất** giống như việc cố nhét một cuốn bách khoa toàn thư vào một chiếc vali nhỏ. Thông tin chi tiết bị nén méo mó và mất mát nghiêm trọng.

---

## 2. COLPALI LÀ GÌ? (Ý TƯỞNG ĐỘT PHÁ CỦA NĂM 2024)

**ColPali** (*ColBERT + PaliGemma*) là công trình nghiên cứu nổi tiếng của các nhà khoa học Pháp và Stanford (2024).

> **Ý tưởng cốt lõi:** **VỨT BỎ HOÀN TOÀN BƯỚC OCR!** 
> Thay vì đọc chữ chuyển thành text rồi mới mã hóa, hãy để AI **"nhìn thẳng vào bức ảnh"** như mắt bác sĩ.

- **Thị giác (Vision):** Dùng mô hình đa phương thức **PaliGemma-3B** (kết hợp SigLIP nhận diện hình ảnh và Gemma hiểu ngôn ngữ).
- **Đa vector (Multi-Vector):** Không nén ảnh thành 1 vector đơn lẻ, mà chia ảnh thành hàng trăm ô vuông nhỏ và tạo ra **hàng trăm vector cho từng ô**.

---

## 3. CƠ CHẾ ĐA VECTOR (MULTI-VECTOR REPRESENTATION)

Hãy tưởng tượng trang tài liệu Dược thư được chia thành một bàn cờ gồm các ô vuông nhỏ gọi là **Patches**:

```text
+-----------------------+
| Patch 1 | Patch 2 |...|  ---> Mỗi patch được AI phân tích và biến thành 1 Vector (128 chiều)
|---------+---------+---|
| Patch 3 | Patch 4 |...|  ---> Toàn bộ trang ảnh sinh ra ~1.024 Vector độc lập!
|---------+---------+---|
|  ...    |  ...    |...|
+-----------------------+
```

- **Tài liệu (Trang ảnh $D$):** Được biểu diễn bằng một tập hợp gồm $M$ vector:  
  $$D = \{d_1, d_2, d_3, \dots, d_{1024}\}$$
  *(Mỗi vector đại diện cho một góc bảng biểu, một tiêu đề in đậm, hoặc một dòng chữ nhỏ).*

- **Câu hỏi của người dùng (Query $Q$):** Ví dụ: *"Liều dùng Paracetamol cho trẻ em"* có $N$ từ khóa. Mỗi từ khóa cũng được biến thành 1 vector riêng:  
  $$Q = \{q_1, q_2, q_3, \dots, q_N\}$$

---

## 4. TOÁN HỌC CỦA MAXSIM (LATE INTERACTION) - TRÁI TIM CỦA COLPALI

Làm sao để biết trang ảnh $D$ có chứa câu trả lời cho câu hỏi $Q$ hay không? ColPali sử dụng thuật toán **MaxSim (Maximum Similarity Late Interaction)**:

### Công thức toán học:
$$S(Q, D) = \sum_{i=1}^{N} \max_{j=1}^{M} \left( q_i \cdot d_j ight)$$

### Giải thích bằng lời dễ hiểu nhất:
1. **Bước 1 (Tìm độ khớp tối đa $\max$):** 
   - Lấy từ thứ nhất trong câu hỏi (ví dụ từ: `"Paracetamol"`). 
   - Cho vector của từ này đi "dò" khắp 1.024 ô vuông trên bức ảnh.
   - Tìm ô vuông nào trên bức ảnh giống từ `"Paracetamol"` nhất và lấy điểm số cao nhất đó ($\max$).
2. **Bước 2 (Lặp lại cho các từ còn lại):**
   - Làm tương tự cho từ `"Liều dùng"` $ightarrow$ tìm được ô chứa bảng liều dùng trên ảnh.
   - Làm tương tự cho từ `"Trẻ em"` $ightarrow$ tìm được ô ghi dòng chữ đối tượng trẻ em.
3. **Bước 3 (Cộng dồn $\sum$):**
   - Cộng tổng điểm số cao nhất của từng từ lại với nhau.
   - Nếu bức ảnh chứa đầy đủ các chi tiết mà câu hỏi cần tìm (dù mỗi chi tiết nằm ở một góc khác nhau trên trang giấy), tổng điểm $S(Q, D)$ sẽ **đạt cực đại**!

```mermaid
graph LR
    subgraph "Câu hỏi (Query Tokens)"
        Q1["'Paracetamol'"]
        Q2["'Liều dùng'"]
        Q3["'Trẻ em'"]
    end

    subgraph "1024 Patches của Trang Ảnh"
        P1["Patch Tiêu đề thuốc"]
        P2["Patch Bảng liều lượng"]
        P3["Patch Chú thích chân trang"]
    end

    Q1 -->|Khớp cao nhất Max| P1
    Q2 -->|Khớp cao nhất Max| P2
    Q3 -->|Khớp cao nhất Max| P3

    P1 & P2 & P3 --> SUM["CỘNG TỔNG ĐIỂM (Sum of Max) => Điểm Sim Cuối Cùng"]
```

---

## 5. TẠI SAO LẠI GỌI LÀ "LATE INTERACTION" (TƯƠNG TÁC MUỘN)?

Có 3 phong cách tính toán tìm kiếm trong AI:

| Kiến trúc | Cách hoạt động | Ưu điểm | Nhược điểm |
| :--- | :--- | :--- | :--- |
| **1. Bi-Encoder (Cosine thường)** | Nén cả ảnh thành 1 vector, cả câu hỏi thành 1 vector rồi nhân vô hướng $\cos(q, d)$. | Siêu nhanh, tốn ít bộ nhớ. | Rất kém chi tiết, mất hết cấu trúc bảng biểu. |
| **2. Cross-Encoder (Early Interaction)** | Nhét cả ảnh và câu hỏi vào mô hình cùng một lúc để mạng nơ-ron tự soi từng chi tiết. | Cực kỳ chính xác. | **Chậm kinh hoàng!** Phải chạy lại mô hình cho từng ảnh trong kho dữ liệu, không thể scale. |
| **3. ColPali (Late Interaction)** | **Mã hóa trước độc lập:** 1.828 ảnh được tính vector sẵn lưu vào DB. Khi người dùng hỏi, chỉ tính phép nhân ma trận MaxSim ở bước cuối cùng! | **Chính xác ngang Cross-Encoder nhưng tốc độ tìm kiếm nhanh như Bi-Encoder!** | Tốn dung lượng lưu trữ vector hơn (vì lưu nhiều vector/ảnh). |

---

## 6. SO SÁNH TRỰC DIỆN 3 THẾ HỆ TRUY XUẤT TÀI LIỆU

```text
===================================================================================================================
Thế hệ                   | Kỹ thuật chính            | Nhận diện bảng / sơ đồ | Điểm nDCG@10 (Benchmark ViDoRe)
-------------------------------------------------------------------------------------------------------------------
Thế hệ 1 (Truyền thống)  | OCR + BM25 (Từ khóa)      | Kém (Bị vỡ hàng/cột)   | 0.3500
Thế hệ 2 (Dense Vector)  | OCR + BGE-M3 (1 Vector)   | Trung bình             | 0.4500
Thế hệ 3 (SOTA ColPali)  | Multi-Vector MaxSim (VLM) | Xuất sắc (Giữ ảnh gốc) | 0.8120 (Gấp đôi thế hệ cũ)
===================================================================================================================
```

---

## 7. BÀI HỌC VÀ KẾT QUẢ THỰC TẾ TRONG ĐỒ ÁN

1. **Hiệu năng lý thuyết quốc tế:** Trên bộ dữ liệu chuẩn quốc tế ViDoRe (tài liệu tài chính, y khoa tiếng Anh/Pháp), ColPali giữ kỷ lục thế giới với điểm nDCG@10 vượt mốc **0.8120**.
2. **Thách thức thực tế trên 1.828 trang Dược thư tiếng Việt:**
   - **Tài nguyên GPU:** ColPali có kích thước 3 Tỷ tham số. Chạy trên GPU Google Colab T4 (15GB VRAM) bắt buộc phải áp dụng kỹ thuật nén **4-bit Quantization (BitsAndBytes)** để không bị tràn VRAM.
   - **Bài toán Zero-shot tiếng Việt:** Mô hình gốc được huấn luyện chính bằng tài liệu tiếng Anh. Khi truy xuất 1 trang duy nhất giữa 1.828 trang Dược thư tiếng Việt chuyên ngành, mô hình xác định đúng vùng tài liệu trong Top 20–50 nhưng cần được **Fine-tune LoRA trên tiếng Việt** để bứt phá lên Top 10 tuyệt đối.

---

## 8. TÓM TẮT 3 CÂU DÀNH CHO THUYẾT TRÌNH BẢO VỆ

> 1. *"Hệ thống của em không dùng OCR vì OCR làm phá vỡ cấu trúc dạng bảng và phác đồ điều trị của sách Dược thư."*  
> 2. *"Em sử dụng ColPali để giữ nguyên bản tài liệu dạng ảnh, phân rã trang giấy thành lưới các vector độc lập (Multi-Vector)."*  
> 3. *"Thuật toán MaxSim cho phép từng từ khóa trong câu hỏi tự tìm đến đúng vị trí ô bảng tương ứng trên ảnh mà không bị ảnh hưởng bởi độ dài hay sự phức tạp của trang sách."*
