# PHÂN TÍCH KIẾN TRÚC ĐỒ THỊ & AN TOÀN Y KHOA TRONG ĐÁNH GIÁ RAG

Tài liệu này tổng hợp và phân tích chuyên sâu hai bài toán kiến trúc then chốt trong hệ thống Y khoa Multimodal RAG (MRAG):
1. **Thiết kế Node trong Graph Database**: Lưu trữ toàn bộ nội dung (`Content-Rich Node`) vs Chỉ lưu khóa liên kết (`Key-Only Node`).
2. **Lựa chọn mô hình biểu diễn tri thức y khoa**: `Document Grounding Graph` (Đồ thị neo tài liệu phân cấp) vs `Entity Knowledge Graph` (Đồ thị thực thể - quan hệ ngữ nghĩa) dưới góc nhìn **an toàn y khoa không sai số (Zero-Error Tolerance)**.

---

## PHẦN 1: THIẾT KẾ NODE TRONG GRAPH DATABASE (CONTENT-RICH VS. KEY-ONLY)

### 1.1 Đặt vấn đề và Hiện trạng

Trong hệ thống Neo4j hiện tại, một node `:Chunk` lưu trữ đầy đủ các thuộc tính văn bản:
```cypher
(:Chunk {
    id: "00006375_rigevidon-217-2401_074ed6f5.json_19",
    content: "Levonorgestrel hấp thu nhanh và hoàn toàn qua đường tiêu hóa...",
    text_hash: "006d6b3e05bec3349ed6b8032a9ecb91",
    source_name: "longchau",
    trust_score: 0.75
})
```

### 1.2 Bảng so sánh 2 trường phái thiết kế

| Tiêu chí | Trường phái A: Content-Rich Node (Hiện tại) | Trường phái B: Key-Only Node (Khuyến nghị chuẩn hóa) |
| :--- | :--- | :--- |
| **Bản chất Node** | Chứa toàn bộ nội dung văn bản (`content` dài 500 - 3,000 ký tự). | Chỉ chứa `chunk_id`, `trust_score`, `source_name`. Content lưu tại Parquet/Qdrant. |
| **Tiêu tốn RAM Neo4j** | **Rất cao**: 204,738 chunk × ~1.5KB text ≈ 300MB - 500MB bộ nhớ heap chỉ để giữ chuỗi ký tự. | **Cực thấp**: Chỉ lưu UUID/ID và pointers. Đồ thị siêu nhẹ, tải nhanh vào RAM cache. |
| **Nguyên lý thiết kế** | Vi phạm nguyên tắc **Separation of Concerns** (Neo4j vừa làm Graph Traversal vừa làm Document Store). | Tuân thủ đúng vai trò: **Neo4j chỉ duyệt quan hệ (Topology), Vector DB/Parquet làm Storage**. |
| **Tính đồng nhất dữ liệu** | Dễ phân mảnh (Khi cập nhật text phải update đồng thời Parquet, Qdrant và Neo4j). | **Single Source of Truth**: Text nằm cố định tại Parquet/Data Lake, Qdrant giữ vector + snippet. |
| **Độ trễ Graph Traversal** | Chậm hơn khi mở rộng hàng triệu quan hệ do page cache bị phình to bởi text. | Cực nhanh: Tối ưu hóa tối đa thuật toán Breadth-First Search (BFS) và Dijkstra. |
| **Độ phức tạp ứng dụng** | Đơn giản: Một câu Cypher trả về ngay text để prompt LLM. | Cần 1 bước JOIN ngoại suy: Graph trả về `id` -> Lấy payload từ Qdrant hoặc Parquet. |

### 1.3 Quy trình truy xuất tối ưu (Standard 2-Tier Architecture)

```
[User Query] 
     │
     ▼
[Qdrant / BM25 Hybrid Retrieval]  ──► Trả về Top-K candidates: [chunk_id_1, chunk_id_2, ...]
     │
     ▼
[Neo4j Key-Only Graph Lookup]
     │  MATCH (c:Chunk {id: $chunk_id})
     │  OPTIONAL MATCH (c)-[:ILLUSTRATED_BY]->(img:Image)
     │  OPTIONAL MATCH (doc:Document)-[:CONTAINS]->(c)
     ▼
[Topology Context Enrichment]    ──► Thu về: {image_ids, bbox, document_metadata, page_no}
     │
     ▼
[Parquet / Cache Payload Fetch]  ──► Lấy Full Content theo chunk_id
     │
     ▼
[LLM Medical Reasoner]           ──► Sinh câu trả lời kèm Trích dẫn & Ảnh biểu đồ y khoa
```

> **Kết luận kiến trúc**: Việc tinh giản Node thành `Key-Only` là chuẩn kỹ thuật cho hệ sinh thái Big Data quy mô lớn. Tuy nhiên, ở quy mô đồ án (~204,000 nodes), việc lưu `content` trực tiếp trong Node là sự đánh đổi chấp nhận được (Trade-off) nhằm giảm thiểu độ phức tạp tích hợp khi chạy thực nghiệm `eval_graphrag.py`.

---

## PHẦN 2: TẠI SAO ENTITY GRAPH KHÔNG ĐỦ AN TOÀN TRONG Y KHOA?

### 2.1 Bản chất của Tri thức Y khoa: Tính phụ thuộc Điều kiện (Conditional Facts)

Trong các hệ thống Knowledge Graph tổng quát (Wikidata, DBpedia), các quan hệ thường mang tính bất biến hoặc nhị phân:
- `(Hà Nội)-[:LÀ_THỦ_ĐÔ]->(Việt Nam)` → Tuyệt đối đúng.

Tuy nhiên, trong Y khoa, **không có sự thật nhị phân đơn giản**. Mọi chỉ định hay chống chỉ định đều bị ràng buộc bởi đa chiều điều kiện:
1. **Giai đoạn sinh lý đặc thù** (Tam cá nguyệt thai kỳ, cho con bú).
2. **Chức năng cơ quan** (Độ thanh thải Creatinine $CrCl$, mức lọc cầu thận $eGFR$, men gan $ALT/AST$).
3. **Liều lượng và thời gian tích lũy** (Liều điều trị vs Liều độc, dùng cấp tính vs Dùng mạn tính).
4. **Bệnh lý nền phối hợp** (Comorbidities: Đái tháo đường kết hợp suy tim, loét dạ dày kết hợp rung nhĩ).
5. **Cơ chế hiệp đồng tương tác** (Tương tác thuốc 3 bên - 3-way interactions).

### 2.2 Phân tích rủi ro tử vong: Điển hình lâm sàng

#### Trường hợp 1: Warfarin và Thai kỳ (Phụ nữ mang thai)
- **Văn bản chuẩn Dược thư Quốc gia**:
  > *"Warfarin qua được hàng rào nhau thai và có nguy cơ cao gây dị tật thai nhi nghiêm trọng (hội chứng warfarin ở thai nhi) trong 3 tháng đầu thai kỳ, đồng thời gây xuất huyết nặng dẫn đến thai chết lưu ở 3 tháng cuối thai kỳ. Do đó chống chỉ định tuyệt đối trong tam cá nguyệt 1 và 3. Trong 3 tháng giữa thai kỳ, nếu bệnh nhân mang van tim cơ học nhân tạo và nguy cơ huyết khối đe dọa tính mạng người mẹ, bác sĩ chuyên khoa tim mạch có thể cân nhắc sử dụng thận trọng dưới sự giám sát chặt chẽ của chỉ số INR."*
- **Khi LLM / NER trích xuất thành Entity Graph**:
  ```cypher
  // Trích xuất sai lệch do lược bỏ ngữ cảnh:
  (:Drug {name: "Warfarin"})-[:CHỐNG_CHỈ_ĐỊNH]->(:Population {name: "Phụ nữ mang thai"})
  ```
  **Hậu quả**:
  - Nếu bệnh nhân mang van tim cơ học ở tháng thứ 5 (tam cá nguyệt 2) cần điều trị khẩn cấp, hệ thống Entity Graph máy móc sẽ chặn hoàn toàn phác đồ, dẫn đến nguy cơ huyết khối kẹt van tim gây tử vong người mẹ.
  - Ngược lại, nếu một hệ thống cố tạo quan hệ `[:CÓ_THỂ_DÙNG]`, bệnh nhân ở tuần thứ 8 uống thuốc sẽ dẫn đến thai nhi dị tật sọ mặt và xương vĩnh viễn.

#### Trường hợp 2: Metformin và Suy thận (Ranh giới độ lọc cầu thận)
- **Tri thức y khoa**:
  - $eGFR \ge 60 \text{ mL/min/1.73m}^2$: Sử dụng liều thông thường.
  - $45 \le eGFR < 60$: Tối đa 1000 mg/ngày, theo dõi chức năng thận mỗi 3-6 tháng.
  - $30 \le eGFR < 45$: Thận trọng cao độ, giảm 50% liều, không khởi đầu điều trị mới.
  - $eGFR < 30$: **Chống chỉ định tuyệt đối** do nguy cơ nhiễm toan acid lactic đe dọa tử vong.
- **Biểu diễn Entity Graph**: Không thể mô hình hóa hàm số liên tục của chỉ số xét nghiệm $eGFR$ vào một cạnh đồ thị cứng nhắc mà không làm mất thông tin liều lượng.

---

### 2.3 So sánh đối chiếu 2 trường phái đồ thị trong RAG Y khoa

| Tiêu chí | Entity Knowledge Graph (Tri thức Thực thể) | Document Grounding Graph (Đồ án MRAG áp dụng) |
| :--- | :--- | :--- |
| **Mô hình hóa** | `(Thuốc)-[:CHỐNG_CHỈ_ĐỊNH]->(Bệnh/Đối tượng)` | `(Source) -> (Document) -> (Page) -> (Chunk) <-> (Image)` |
| **Tỷ lệ lỗi trích xuất (NER/RE)** | **20% - 35%**: Các thực thể thuốc biệt dược, tên hóa học, từ đồng nghĩa bị trích sai hoặc gán nhãn sai quan hệ. | **0%**: Cấu trúc đồ thị được dựng trực tiếp từ metadata phân cấp của tài liệu gốc. |
| **Bảo tồn ngữ cảnh lâm sàng** | **Kém**: Toàn bộ điều kiện về liều, thời gian, xét nghiệm $CrCl$ bị gọt đẽo thành cạnh nhị phân. | **Toàn vẹn 100%**: Lưu giữ nguyên văn toàn bộ mệnh đề điều kiện, cảnh báo trong Chunk. |
| **Dữ liệu phi văn bản (Multimodal)** | **Không thể**: Không có cơ chế gắn bảng tra cứu liều hay sơ đồ thuật toán điều trị. | **Bản địa (Native)**: Liên kết trực tiếp qua cạnh `[:ILLUSTRATED_BY]` đến ảnh macro crop (:Image). |
| **Khả năng giải trình & Pháp lý** | Khó giải trình: Khi AI kê đơn sai, không thể chứng minh cạnh đồ thị đó do ai phát biểu hay trích từ trang sách nào. | **Minh bạch pháp lý 100%**: Mọi thông tin dẫn xuất đều truy ngược chính xác đến trang sách Dược thư cụ thể (`page_no`, `bbox`). |

```mermaid
graph TD
    subgraph Entity_Graph_Dangerous ["Entity Graph (Rủi ro mất thông tin)"]
        D1[Warfarin] -->|CHỐNG CHỈ ĐỊNH| P1[Phụ nữ mang thai]
        note1[Mất điều kiện: Tam cá nguyệt 1, 2 hay 3?<br/>Liều bao nhiêu? Nguy cơ INR?]
    end

    subgraph Document_Grounding_Safe ["Document Grounding Graph (Đồ án MRAG)"]
        S[Source: Dược Thư 2022] --> Doc[Document: Chuyên luận Warfarin]
        Doc --> Page[Page: 245]
        Page --> Chunk[Chunk: Trọn vẹn ngữ cảnh lâm sàng kèm điều kiện]
        Chunk -.->|ILLUSTRATED_BY| Img[Image: Bảng theo dõi INR & Phác đồ]
    end
```

---

## PHẦN 3: GIẢI PHÁP KẾT HỢP (HYBRID ANCHORED GRAPH) NẾU MUỐN MỞ RỘNG

Nếu trong tương lai bắt buộc phải triển khai đồ thị thực thể (Entity Graph) để phục vụ suy diễn đa chặng (Multi-hop Reasoning), hệ thống **bắt buộc phải tuân thủ nguyên tắc "Evidence Anchoring"** nhằm đảm bảo an toàn tính mạng:

### 3.1 Cấu trúc Edge có Thuộc tính Ngữ cảnh & Neo nguồn (Attributed Anchored Edge)

Không bao giờ tạo một quan hệ trần trụi. Mọi cạnh đều phải là một **Rich-Edge**:

```cypher
(:Drug {name: "Warfarin"})
  -[:CONTRAINDICATED_TO {
      condition: "Tam cá nguyệt 1 và 3 thai kỳ; eGFR < 15",
      severity: "Tuyệt đối (Fatal Risk)",
      evidence_quote: "Warfarin qua được nhau thai gây dị tật...",
      evidence_chunk_id: "duoc_thu_quoc_gia_page_0245_chunk_03",
      source_page: 245,
      trust_score: 1.0,
      verified_by_expert: true
  }]->(:Population {name: "Phụ nữ mang thai"})
```

### 3.2 Quy tắc Vàng trong Vận hành RAG Y tế

1. **Graph chỉ dùng để định hướng tìm kiếm (Navigation)**: Đồ thị tri thức chỉ được dùng để gợi ý các thực thể liên quan tiềm năng, không bao giờ dùng tri thức trên cạnh để tự động trả lời người bệnh.
2. **Chunk Text là nguồn chân lý duy nhất (Ground Truth Evidence)**: Trước khi LLM tạo câu trả lời, hệ thống bắt buộc phải tải Chunk gốc tương ứng với cạnh đó đưa vào Prompt context.
3. **Medical Disclaimer & Citation Enforcement**: Mọi phản hồi liên quan đến chống chỉ định và tương tác thuốc bắt buộc phải trích dẫn số trang, nguồn tài liệu và nguyên văn câu điều kiện từ Dược thư Quốc gia.

---

## KẾT LUẬN & ĐỊNH HƯỚNG BẢO VỆ ĐỒ ÁN

Khi bảo vệ trước Hội đồng Khoa học về lý do đồ án lựa chọn **Document Grounding Graph** thay vì **Entity Knowledge Graph**:

> *"Y khoa là lĩnh vực đòi hỏi độ chính xác tuyệt đối (Zero-Tolerance for Hallucination). Việc biến đổi tri thức y học phức tạp thành các bộ ba thực thể (Triples) bằng mô hình ngôn ngữ vừa gây mất mát nghiêm trọng các điều kiện lâm sàng sống còn (tam cá nguyệt thai kỳ, mức lọc cầu thận, liều lượng tích lũy), vừa làm đứt gãy khả năng hiển thị các biểu đồ, lưu đồ điều trị trực quan. Do đó, đồ án kiên định chọn mô hình **Document Grounding Graph** kết hợp **2-Stage Hybrid Retrieval**: Đồ thị chịu trách nhiệm bảo toàn cấu trúc văn bản và neo giữ bằng chứng đa phương thức (Ảnh/Bảng biểu), trong khi LLM tiếp cận nguyên bản ngữ cảnh để đưa ra khuyến nghị an toàn, có căn cứ kiểm chứng pháp lý rõ ràng."*\n