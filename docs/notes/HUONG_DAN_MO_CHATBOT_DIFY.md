# HƯỚNG DẪN VẬN HÀNH CHATBOT MULTIMODAL MEDICAL RAG (DIFY + FASTAPI)

Tài liệu này hướng dẫn chi tiết cách kiểm tra, khởi động, tắt và sử dụng Chatbot Dược phẩm Đa phương thức đúng chuẩn.

---

## 1. Giải thích lỗi `[Errno 10048] bind on address ('0.0.0.0', 8001)`
Khi bạn thấy dòng thông báo:
```text
ERROR: [Errno 10048] error while attempting to bind on address ('0.0.0.0', 8001): 
[winerror 10048] only one usage of each socket address (protocol/network address/port) is normally permitted
```
* **Ý nghĩa:** Cổng `8001` **đã và đang có một tiến trình API Gateway chạy sẵn rồi!** 
* Hệ điều hành Windows không cho phép mở cùng lúc 2 tiến trình lắng nghe trên cùng 1 cổng `8001`.
* **Kết luận:** **Hệ thống API Gateway đã đang hoạt động hoàn toàn bình thường**, bạn không cần phải chạy lại lệnh khởi động nữa.

---

## 2. Các lệnh kiểm tra & quản lý cổng 8001 (PowerShell)

### A. Kiểm tra xem API Gateway có đang chạy không:
Mở PowerShell và chạy lệnh:
```powershell
curl.exe -s http://localhost:8001/health
```
👉 Nếu màn hình trả về:
```json
{"status":"healthy","qdrant_connected":true,"neo4j_connected":true,...}
```
nghĩa là **Server đang chạy cực tốt**, sẵn sàng phục vụ Chatbot.

---

### B. Kiểm tra tiến trình (PID) nào đang chiếm cổng 8001:
```powershell
Get-NetTCPConnection -LocalPort 8001 -State Listen | Select-Object LocalAddress, LocalPort, OwningProcess
```

---

### C. Cách Tắt Server (khi muốn khởi động lại từ đầu):
Nếu bạn muốn tắt tiến trình cũ để chạy lại từ cửa sổ dòng lệnh riêng:
```powershell
# Tắt tiến trình đang chiếm cổng 8001
Get-NetTCPConnection -LocalPort 8001 -State Listen | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }
```

---

### D. Khởi động lại Server chuẩn:
Sau khi đã tắt tiến trình cũ, chạy lệnh:
```powershell
cd E:\TLCN\RAG
.venv\Scripts\python.exe -m uvicorn src.api_gateway:app --host 0.0.0.0 --port 8001
```

---

## 3. Kiến trúc luồng gọi dữ liệu (Từ Chatbot Dify ra API)

```
[Trình duyệt Web của bạn]
       │
       ▼ (Truy cập chat)
http://localhost/app/a959425b-50a4-43fa-b543-04d8e59b7c0c/configuration
       │
       ▼ (Dify Container gửi HTTP Tool Call)
http://host.docker.internal:8001/api/v1/retrieve/hybrid-all
       │
       ▼ (API Gateway - Máy thật Windows xử lý)
├── 1. Qdrant: Lấy văn bản Dược thư & Thuốc
├── 2. Neo4j: Kiểm tra tương tác / chống chỉ định (Safety Alert)
└── 3. PageAnnotator: Cắt & Khoanh đỏ bounding box trang sách scan
       │
       ▼ (Trả về JSON kèm Link ảnh cho Dify)
http://localhost:8001/images/annotated/annotated_pXXXX_...png
       │
       ▼ (Dify hiển thị Markdown trên trình duyệt)
![Minh chứng Dược thư](http://localhost:8001/images/annotated/...)
```

---

## 4. Danh sách câu hỏi mẫu kiểm tra minh chứng ảnh trên Chatbot

Bạn mở trình duyệt tại:  
👉 **`http://localhost/app/a959425b-50a4-43fa-b543-04d8e59b7c0c/configuration`**  
Bấm nút **Thử nghiệm (Preview Chat)** ở cột bên phải và dán thử các câu hỏi này:

1. **Test Biệt dược & Liều lượng Amoxicillin (Duramox):**
   > *"Duramox là thuốc gì, liều dùng cho trẻ em theo Dược thư thế nào? Cho tôi xem ảnh Dược thư."*
   * *Kỳ vọng:* Hệ thống nhận diện Duramox là Amoxicillin, hiển thị bảng liều và đính kèm **ảnh scan trang 206 khoanh đỏ**.

2. **Test Cảnh báo ngộ độc & Phác đồ giải độc Paracetamol (Panadol Extra):**
   > *"Người hay uống rượu dùng Panadol Extra có sao không? Nếu quá liều thì giải độc bằng thuốc gì theo Dược thư? Cho tôi xem ảnh minh chứng."*
   * *Kỳ vọng:* Báo động tổn thương gan do tích lũy NAPQI, hướng dẫn phác đồ NAC và đính kèm **ảnh scan trang 1273 - 1274 khoanh đỏ**.

3. **Test Chống chỉ định & Tương tác NSAID (Ibuprofen):**
   > *"Ibuprofen có dùng chung được với Warfarin không và có chống chỉ định loét dạ dày không? Cho tôi xem ảnh Dược thư."*
   * *Kỳ vọng:* Cảnh báo xuất huyết tiêu hóa, trích xuất chống chỉ định và đính kèm **ảnh scan trang Dược thư khoanh đỏ**.
