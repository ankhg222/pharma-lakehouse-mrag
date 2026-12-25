"""
BƯỚC 3: SILVER LAYER – NER + Table→Image + Context Chunks
Đọc Bronze JSON → làm giàu dữ liệu → lưu ra silver/

Chạy: python 03_silver_processing.py
"""
import json
import re
from pathlib import Path
from html2image import Html2Image   # pip install html2image
import spacy                        # pip install spacy; python -m spacy download xx_ent_wiki_sm

# ── Config ────────────────────────────────────────────────────────────────────
BRONZE_DIR = Path("bronze")
SILVER_DIR = Path("silver")
TABLE_IMG_DIR = Path("silver/table_images")
SILVER_DIR.mkdir(exist_ok=True)
TABLE_IMG_DIR.mkdir(exist_ok=True)

# NLP model (multilingual NER)
try:
    nlp = spacy.load("xx_ent_wiki_sm")
    NER_ENABLED = True
except:
    print("[WARN] spaCy model chưa cài. Bỏ qua NER. Chạy: python -m spacy download xx_ent_wiki_sm")
    NER_ENABLED = False

# ── Render bảng HTML → PNG (phục vụ ColPali) ─────────────────────────────────
hti = Html2Image(output_path=str(TABLE_IMG_DIR))

def table_to_image(table_html: str, chunk_id: str) -> str | None:
    """Render HTML table → PNG, trả về đường dẫn file"""
    try:
        html = f"""
        <html><head><style>
        body{{background:#fff;font-family:Arial,sans-serif;font-size:13px;padding:12px}}
        table{{border-collapse:collapse;width:100%}}
        th,td{{border:1px solid #555;padding:6px 10px;text-align:left}}
        th{{background:#1a3a5c;color:#fff}}
        tr:nth-child(even){{background:#f5f5f5}}
        </style></head><body>{table_html}</body></html>
        """
        fname = f"table_{chunk_id}.png"
        hti.screenshot(html_str=html, save_as=fname)
        return str(TABLE_IMG_DIR / fname)
    except Exception as e:
        print(f"  [WARN] Không render được bảng {chunk_id}: {e}")
        return None

# ── NER: Trích xuất thực thể y khoa ──────────────────────────────────────────
# Từ khóa y khoa Việt Nam cơ bản (fallback khi không có spaCy)
DRUG_PATTERNS = re.compile(
    r"\b(Warfarin|Aspirin|Metformin|Amoxicillin|Atorvastatin|Lisinopril|Omeprazole"
    r"|Paracetamol|Ibuprofen|Furosemide|Digoxin|Amlodipine|Metoprolol|Simvastatin)\b",
    re.IGNORECASE
)
DISEASE_PATTERNS = re.compile(
    r"\b(tăng huyết áp|suy tim|tiểu đường|đái tháo đường|ung thư|nhiễm khuẩn"
    r"|viêm phổi|đột quỵ|nhồi máu cơ tim|suy thận|suy gan|rối loạn nhịp tim)\b",
    re.IGNORECASE
)

def extract_entities(text: str) -> dict:
    entities = {"drugs": [], "diseases": [], "others": []}

    # Rule-based (nhanh, không cần GPU)
    entities["drugs"]    = list(set(DRUG_PATTERNS.findall(text)))
    entities["diseases"] = list(set(DISEASE_PATTERNS.findall(text)))

    # spaCy NER (nếu có)
    if NER_ENABLED:
        doc = nlp(text[:5000])  # giới hạn để không quá chậm
        for ent in doc.ents:
            if ent.label_ in ["MISC", "ORG", "PER"]:
                entities["others"].append({"text": ent.text, "label": ent.label_})

    return entities

# ── Graph Edge Detection ──────────────────────────────────────────────────────
INTERACTION_HEADINGS = ["tương tác thuốc", "tương tác", "drug interaction"]
CONTRAINDICATION_HEADINGS = ["chống chỉ định", "contraindication"]
SIDE_EFFECT_HEADINGS = ["tác dụng phụ", "tác dụng không mong muốn", "adverse effect"]

def detect_relation_type(context_path: str) -> str | None:
    path_lower = context_path.lower()
    if any(kw in path_lower for kw in INTERACTION_HEADINGS):
        return "INTERACTS_WITH"
    if any(kw in path_lower for kw in CONTRAINDICATION_HEADINGS):
        return "CONTRAINDICATED_IN"
    if any(kw in path_lower for kw in SIDE_EFFECT_HEADINGS):
        return "HAS_SIDE_EFFECT"
    return None

# ── Main Processing ───────────────────────────────────────────────────────────
def process_file(bronze_file: Path):
    data = json.loads(bronze_file.read_text(encoding="utf-8"))
    meta   = data["metadata"]
    chunks = data["chunks"]
    raw    = data["raw_blocks"]

    silver_chunks = []
    graph_edges_suggested = []  # Gợi ý cạnh cho Knowledge Graph

    for chunk in chunks:
        sc = dict(chunk)  # copy

        # NER
        sc["entities"] = extract_entities(chunk["content"])

        # Detect relation type từ heading context
        rel_type = detect_relation_type(chunk["context_path"])
        sc["relation_type"] = rel_type

        # Nếu là quan hệ thuốc → gợi ý graph edge
        if rel_type and sc["entities"]["drugs"]:
            title_drugs = DRUG_PATTERNS.findall(meta["title"])
            for drug in sc["entities"]["drugs"]:
                for src_drug in (title_drugs or ["UNKNOWN"]):
                    graph_edges_suggested.append({
                        "source": src_drug,
                        "target": drug,
                        "relation": rel_type,
                        "evidence_url": meta["url"],
                        "evidence_text": chunk["content"][:200]
                    })

        # Table → PNG (phục vụ ColPali training)
        sc["table_image_path"] = None
        if chunk["type"] == "table":
            # Tìm raw block tương ứng có table_html
            matching = [b for b in raw if b["type"] == "table_markdown"
                        and b["content"] == chunk["content"]]
            if matching and "table_html" in matching[0]:
                img_path = table_to_image(matching[0]["table_html"], chunk["chunk_id"])
                sc["table_image_path"] = img_path

        silver_chunks.append(sc)

    # Lưu Silver
    silver_data = {
        "metadata": meta,
        "chunks": silver_chunks,
        "graph_edges_suggested": graph_edges_suggested,
        "stats": {
            "total_chunks": len(silver_chunks),
            "table_chunks": sum(1 for c in silver_chunks if c["type"] == "table"),
            "graph_edges": len(graph_edges_suggested),
        }
    }

    out_file = SILVER_DIR / bronze_file.name
    out_file.write_text(json.dumps(silver_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [OK] {bronze_file.name} -> {len(silver_chunks)} chunks, {len(graph_edges_suggested)} graph edges")

def main():
    files = list(BRONZE_DIR.glob("*.json"))
    print(f"[START] Xử lý {len(files)} file Bronze")
    for f in files:
        silver_out = SILVER_DIR / f.name
        if silver_out.exists():
            print(f"  [SKIP] {f.name}")
            continue
        process_file(f)
    print("[DONE]")

if __name__ == "__main__":
    main()
