# BÁO CÁO KHOA HỌC: PHƯƠNG PHÁP PHÂN ĐOẠN TÀI LIỆU VĨ MÔ THÍCH ỨNG (ADAPTIVE MACRO DOCUMENT SEGMENTATION) CHO HỆ THỐNG VISION-RAG

> **Đề tài:** Ứng dụng Mô hình Thị giác Đa thể thức (Vision-RAG / ColQwen) trong Tra cứu Dược thư Quốc gia Việt Nam  
> **Nội dung:** Báo cáo kỹ thuật chi tiết về giải thuật tiền xử lý và phân đoạn ảnh tài liệu đa bố cục  
> **Thời gian cập nhật:** 10/2026  

---

## 1. ĐẶT VẤN ĐỀ & ĐỘNG LỰC NGHIÊN CỨU

### 1.1. Đặc thù dữ liệu Dược thư Quốc gia Việt Nam
Dược thư Quốc gia Việt Nam (ĐTQGVN) là tài liệu chuẩn y tế có cấu trúc văn bản đặc thù:
1. **Bố cục chính:** Dạng **2 cột dọc song song** (~90% số trang).
2. **Tiêu đề phân mục lớn:** Căn giữa trang vắt ngang qua rãnh chia cột (ở đầu các chương, phần hướng dẫn, phụ lục).
3. **Bảng biểu phức tạp (Tables):** Khung lưới ô cờ hoàn chỉnh, thường trải dài hết bề ngang trang và ngắt ngang luồng đọc 2 cột.
4. **Sơ đồ / Lưu đồ (Flowcharts / Diagrams):** Tập hợp các hộp chữ nhật rời rạc nối nhau bằng hệ thống mũi tên đa hướng (ví dụ: sơ đồ cơ chế hấp thu, chuyển hóa, thải trừ của thuốc).

### 1.2. Hạn chế của các phương pháp phân đoạn hiện hành
- **Phương pháp cắt đôi cố định ($W/2$):** Bị xẻ đứt đôi bảng biểu, chém gãy sơ đồ lưu đồ và cắt đôi chữ ở các tiêu đề lớn căn giữa.
- **Phương pháp Deep Learning (Surya Layout, LayoutLMv3, Nougat):**
  - Mắc lỗi **Xé vụn vi mô (Over-segmentation):** Cắt nhỏ trang thành 15–25 mảnh vụn (tách rời từng đoạn văn con, dòng chú thích, tiêu đề phụ).
  - **Mất ngữ cảnh liên tục (Loss of Contextual Continuity):** Trong Dược thư, một chuyên luận thuốc có cấu trúc xuyên suốt (*Tên thuốc $\rightarrow$ Chỉ định $\rightarrow$ Liều dùng $\rightarrow$ Tác dụng phụ*). Khi bị cắt vụn thành nhiều ảnh 50–100px, mô hình Vision-RAG (ColQwen) nhận vào các mảnh ảnh không có tên thuốc đầu trang, dẫn đến suy giảm nghiêm trọng độ chính xác truy hồi.
  - **Tốn kém tài nguyên & dễ phát sinh lỗi:** Đòi hỏi GPU VRAM cao, thời gian suy luận chậm (30–60 phút cho 1.700 trang), dễ crash do tràn bộ nhớ (CUDA OOM).

### 1.3. Mục tiêu nghiên cứu
Xây dựng một giải thuật **Phân đoạn Vĩ mô Thích ứng (Adaptive Macro Segmentation)** dựa trên Thị giác máy tính thuần túy:
- Giữ nguyên $100\%$ tính toàn vẹn của Bảng biểu, Sơ đồ lưu đồ và Tiêu đề lớn.
- Tự động xẻ đôi các dải văn bản 2 cột sạch để tối ưu hóa độ phân giải cho Vision Transformer.
- Không gán cứng bất kỳ tọa độ nào, tốc độ xử lý siêu tốc trên CPU, bảo toàn trọn vẹn ngữ cảnh cho ColQwen.

---

## 2. KIẾN TRÚC PHƯƠNG PHÁP ĐỀ XUẤT

```
                                  TRANG ẢNH GỐC
                                         │
        ┌────────────────────────────────┴────────────────────────────────┐
        ▼                                                                 ▼
[GIAI ĐOẠN 1: BẢO VỆ TIÊU ĐỀ]                            [GIAI ĐOẠN 2: ĐỊNH VỊ BẢNG & SƠ ĐỒ]
Quét dải đỉnh trang Y < 22%H                             Tách nét ngang/dọc + Morphological Close
-> Nếu có Tiêu đề lớn trải qua tâm:                      -> Gom cụm các ô lưới Bảng & Hộp-Mũi tên Sơ đồ
   Tách riêng khối _title.png (100% W)                   -> Trích xuất BBox, giữ NGUYÊN 100% bề ngang:
                                                            _graphic.png (Bảng & Sơ đồ trọn vẹn)
                                         │
                                         ▼
                      [GIAI ĐOẠN 3: XỬ LÝ CÁC DẢI VĂN BẢN XEN KẼ]
                      Quét rãnh giữa X bằng Vertical Projection + Gaussian
                                         │
                          [Gutter Feasibility Check (PA1)]
                          Rãnh giữa X có thực sự là khe trắng?
                                         │
                        ┌────────────────┴────────────────┐
                        ▼                                 ▼
                 [ĐẠT CHUẨN > 84%]                 [CÓ NÉT VẼ ĐÂM QUA]
                 (Văn bản 2 cột sạch)              (Hình vẽ / Công thức rộng)
                        │                                 │
                 Xẻ đôi thành 2 cột:               TỪ CHỐI XẺ ĐÔI, giữ
                 • _col1 (Cột trái)                nguyên 100% bề ngang:
                 • _col2 (Cột phải)                • _figure_full.png
```

---

## 3. CÁC KỸ THUẬT CỐT LÕI (CORE METHODOLOGY)

### 3.1. Nhận diện & Gom cụm Đồ họa Vĩ mô (`detect_tables_and_figures`)
Để giải quyết bài toán sơ đồ lưu đồ không có khung lưới khép kín:
1. **Lọc nét cơ sở:**
   - Dùng phép toán hình thái học `cv2.morphologyEx(MORPH_OPEN)` với kernel ngang $\left(\frac{W}{30}, 1\right)$ và kernel dọc $\left(1, \frac{H}{30}\right)$ trên ảnh nhị phân đảo nghịch (`THRESH_BINARY_INV`).
   - Lọc bỏ hoàn toàn các ký tự chữ cái thường, chỉ giữ lại các đoạn kẻ ngang, kẻ dọc và các cạnh hộp chữ nhật.
2. **Gom cụm bằng Morphological Close:**
   - Để nối các hộp chữ nhật rời rạc và các mũi tên liên kết thành 1 khối duy nhất, áp dụng phép toán đóng (Closing) với kernel tỷ lệ thích ứng:
     $$K_{\text{close}} = \text{MORPH\_RECT}\Big(\max(18, 0.035 \times W),\ \max(18, 0.038 \times H)\Big)$$
   - Phép toán này bắc cầu qua các khoảng trắng giữa các hộp và mũi tên, biến toàn bộ sơ đồ lưu đồ thành một vùng liên thông duy nhất.
3. **Phân loại khối đồ họa xen giữa:**
   - Trích xuất đường bao (`cv2.findContours`).
   - Khối được phân loại là đồ họa xen giữa khi thỏa mãn:
     $$\text{Area} > 0.04 \times (W \times H) \quad \text{VÀ} \quad H_{\text{box}} > 55\text{px} \quad \text{VÀ} \quad \Big((X_1 < 0.45W \land X_2 > 0.55W) \lor W_{\text{box}} > 0.60W\Big)$$
   - Toàn bộ khối này được bảo vệ nguyên vẹn $100\%$ bề ngang (`[0, Y_1, W, Y_2]`).

---

### 3.2. Cơ chế Thẩm định Rãnh giữa (Gutter Feasibility Check)
Đây là chốt chặn an toàn (Fail-safe) ngăn chặn tuyệt đối việc xẻ đôi nhầm vào các hình vẽ, công thức toán/hóa học hoặc sơ đồ chưa có khung viền:
- Khi một dải ảnh được đưa vào xem xét xẻ 2 cột tại tọa độ $G_x$:
- Thuật toán trích xuất dải rãnh giữa có độ rộng $2\delta$ ($\delta = \max(4, 0.006 \times W)$):
  $$I_{\text{strip}}(y, x) = \mathbb{I}\big(\text{Gray}(y, x) < 200\big), \quad x \in [G_x - \delta, G_x + \delta]$$
- Tính tỷ lệ các hàng có mực đâm xuyên qua rãnh:
  $$\text{Ink\_Row\_Ratio} = \frac{1}{H_{\text{band}}} \sum_{y=0}^{H_{\text{band}}-1} \max_{x \in [G_x - \delta, G_x + \delta]} I_{\text{strip}}(y, x)$$
- **Quy tắc quyết định:**
  - Nếu $\text{Ink\_Row\_Ratio} < 16\%$: Khẳng định đây là rãnh trắng ngăn cách văn bản 2 cột hợp lệ $\rightarrow$ Cho phép xẻ thành 2 cột (`_col1`, `_col2`).
  - Nếu $\text{Ink\_Row\_Ratio} \ge 16\%$ (có mũi tên, đường nối, hoặc chữ tràn qua rãnh): **Từ chối xẻ đôi**, tự động giữ nguyên $100\%$ bề ngang thành ảnh độc lập (`_figure_full`).

---

### 3.3. Bảo vệ Tiêu đề lớn Căn giữa (`detect_centered_title_box`)
- Quét vùng đầu trang ($Y \in [0, 0.22 \times H]$) nằm dưới dòng header running-line ($Y \ge 95\text{px}$).
- Dùng phép Dilation ngang $(25, 3)$ kết nối các từ trong cùng một dòng.
- Nếu phát hiện dòng chữ có $16\text{px} \le H_{\text{line}} \le 80\text{px}$, chiều rộng $W_{\text{line}} > 0.35W$ và trải ngang qua rãnh giữa ($X_1 < 0.45W \land X_2 > 0.55W$):
  - Xác định là Tiêu đề chung đầu trang.
  - Cắt trọn vẹn khối tiêu đề thành `_title.png` ($Y \in [0, Y_{\text{split}}]$, $W = 100\%$).
  - Phần thân 2 cột bên dưới bắt đầu từ $Y_{\text{split}}$, loại bỏ hoàn toàn hiện tượng chữ tiêu đề bị chém đứt đuôi.

---

### 3.4. Định vị Rãnh xẻ Cột Tự nhiên (`find_optimal_gutter`)
- Chiếu mật độ mực theo phương thẳng đứng (Vertical Ink Projection Profile):
  $$P(x) = \sum_{y=0.04H}^{0.96H} \max\big(0,\ 230 - \text{Gray}(y, x)\big)$$
- Làm mượt đồ thị mực bằng bộ lọc Gauss 1D (`scipy.ndimage.gaussian_filter1d`, $\sigma = 5.0$) để triệt tiêu các gai nhiễu do dấu câu, dấu tiếng Việt hoặc vết bẩn quét trang.
- Tọa độ khe cắt tối ưu là điểm có mật độ mực tối thiểu trong khoảng trung tâm trang:
  $$G_x = \arg\min_{x \in [0.35W, 0.65W]} P_{\text{smooth}}(x)$$

---

## 4. KẾT QUẢ THỰC NGHIỆM TRÊN TẬP DỮ LIỆU ĐTQGVN

Toàn bộ giải thuật đã được triển khai và thực thi trên tập dữ liệu chuẩn gồm **1.703 trang** sách scan độ phân giải cao của Dược thư Quốc gia Việt Nam (Tập 1 & Tập 2).

### 4.1. Thống kê kết quả phân đoạn

| Hạng mục phân đoạn | Nhãn trích xuất (Label) | Số lượng ảnh | Tỷ lệ (%) | Đặc điểm bảo toàn ngữ nghĩa |
| :--- | :--- | :---: | :---: | :--- |
| **Cột văn bản chuẩn** | `col1`, `col2` | **3.280** | $90,88\%$ | Trọn vẹn toàn bộ cột từ trên xuống dưới |
| **Bảng biểu & Sơ đồ lưu đồ** | `graphic`, `graphic_1`, `graphic_2` | **64** | $1,77\%$ | Giữ nguyên $100\%$ bề ngang, không đứt mũi tên/hộp |
| **Tiêu đề lớn đầu trang** | `title` | **14** | $0,39\%$ | Bảo toàn trọn vẹn tên chương/chuyên mục |
| **Văn bản bao quanh bảng & sơ đồ** | `top_col1/2`, `bot_col1/2`, `mid_col1/2` | **250** | $6,93\%$ | Xẻ 2 cột cục bộ ở phần chữ trên/dưới đồ họa |
| **Trang hình vẽ toàn khổ** | `figure_full` | **1** | $0,03\%$ | Gutter check từ chối xẻ, giữ nguyên trang |
| **TỔNG CỘNG** | **Tất cả các khối** | **3.609** | **100%** | **Trung bình ~2,11 ảnh macro / trang gốc** |

---

### 4.2. So sánh hiệu năng với các phương pháp khác

| Tiêu chí đánh giá | Cắt đôi cố định ($W/2$) | Surya Layout (Colab GPU T4) | **Phương pháp đề xuất (Adaptive Macro)** |
| :--- | :---: | :---: | :---: |
| **Số mảnh sinh ra / trang** | 2,00 | $12 - 25$ (bị xé vụn) | **~2,11** (chuẩn vĩ mô) |
| **Bảo toàn Bảng biểu** | ❌ Bị xẻ đôi | ⚠️ Bị tách từng hàng |  **Nguyên vẹn 100% bề ngang** |
| **Bảo toàn Sơ đồ lưu đồ** | ❌ Chém đứt mũi tên | ❌ Bị băm thành từng hộp nhỏ |  **Nguyên vẹn 100% sơ đồ** |
| **Bảo toàn Tiêu đề lớn** | ❌ Bị cắt đôi chữ | ⚠️ Tách rời khỏi thân bài |  **Nguyên vẹn 100% tiêu đề** |
| **Thời gian chạy 1.703 trang** | ~1 phút (CPU) | 35 – 60 phút (GPU) | **2,53 phút (151 giây - CPU)** |
| **Tốc độ xử lý** | ~28 trang/s | ~0,6 trang/s | **11,2 trang/giây** |
| **Yêu cầu phần cứng** | CPU cơ bản | GPU có VRAM $\ge 16$GB | **Chạy trên mọi CPU (12 workers)** |
| **Tỷ lệ lỗi (Error rate)** | $0\%$ | ~3 – 5% (OOM, timeout) | **0% (1.703 / 1.703 trang)** |

---

## 5. Ý NGHĨA ĐỐI VỚI MÔ HÌNH VISION-RAG (COLQWEN)

1. **Tối ưu hóa độ phân giải cho Vision Transformer:**
   - Thay vì nén cả trang $1241 \times 1754$ vào Vision Transformer làm chữ bị mờ, việc phân đoạn thành các khối macro giúp tăng mật độ điểm ảnh hữu ích trên mỗi visual token lên gấp đôi.
2. **Bảo tồn tính toàn vẹn ngữ cảnh (Context Preservation):**
   - Không làm đứt đoạn các mục tra cứu liên tục trong chuyên luận thuốc (ví dụ: *Chống chỉ định, Tác dụng không mong muốn*), giúp cơ chế **Late Interaction (MaxSim)** của ColQwen bắt đúng và đủ mọi từ khóa trong cùng một vector không gian.
3. **Truy hồi chính xác Bảng tra cứu & Sơ đồ:**
   - Khi bác sĩ/dược sĩ tìm kiếm: *"Cơ chế tác dụng của thuốc giải độc"* hoặc *"Bảng liều lượng"*, ColQwen sẽ trích xuất thẳng nguyên vẹn khối `graphic` chứa đầy đủ sơ đồ và bảng số liệu, thay vì chỉ trả về một góc vụn bị cắt cụt.

---

## 6. KẾT LUẬN
Phương pháp **Phân đoạn Tài liệu Vĩ mô Thích ứng** là giải pháp cân bằng tối ưu giữa:
- **Chất lượng biểu diễn ngữ nghĩa của tài liệu** (không xé vụn, không chém đứt đồ họa).
- **Tốc độ và tính khả thi trong môi trường sản xuất** (xử lý hơn 1.700 trang sách trong 2,5 phút trên CPU).

Toàn bộ dữ liệu sau phân đoạn đã được lưu trữ kèm tệp metadata chuẩn hóa:
- **Thư mục ảnh:** `image_pipeline/split_half_pages/` (3.609 tệp ảnh PNG tối ưu).
- **Metadata Manifest:** `image_pipeline/split_segments_manifest.jsonl` (chứa đầy đủ `source_page`, `crop_name`, `label`, `bbox`, `width`, `height`).
