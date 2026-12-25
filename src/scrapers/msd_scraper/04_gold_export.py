"""
BƯỚC 4: GOLD LAYER – Tạo dataset cuối cùng:
  1. chunks.jsonl    → đưa vào Qdrant (text vector)
  2. graph_edges.json → đưa vào Knowledge Graph (Neo4j / NetworkX)
  3. colpali_pairs.jsonl → cặp (query, image_path) cho train ColPali

Chạy: python 04_gold_export.py
"""
import json
from pathlib import Path

SILVER_DIR = Path("silver")
GOLD_DIR   = Path("gold")
GOLD_DIR.mkdir(exist_ok=True)

def main():
    all_chunks = []
    all_edges  = []

    files = list(SILVER_DIR.glob("*.json"))
    print(f"[START] Xử lý {len(files)} file Silver -> Gold")

    for f in files:
        if f.name.startswith("table_"):
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        meta = data["metadata"]

        # 1. Text chunks → Qdrant
        for chunk in data["chunks"]:
            all_chunks.append({
                "chunk_id":     chunk["chunk_id"],
                "content":      chunk["content"],          # text để embed
                "context_path": chunk["context_path"],     # "Tăng HA > Chống chỉ định"
                "source_url":   chunk["source_url"],
                "source_title": chunk["source_title"],
                "type":         chunk["type"],
                "entities":     chunk.get("entities", {}),
                "relation_type":chunk.get("relation_type"),
                "table_image":  chunk.get("table_image_path"),
                # Payload for Qdrant filter
                "payload": {
                    "source":       "msd_manuals",
                    "lang":         "vi",
                    "last_updated": meta.get("last_updated", ""),
                    "authors":      meta.get("authors", []),
                }
            })

        # 2. Graph edges → Knowledge Graph
        for edge in data.get("graph_edges_suggested", []):
            all_edges.append(edge)

    # Export chunks.jsonl (mỗi dòng 1 chunk → stream vào Qdrant)
    chunk_file = GOLD_DIR / "chunks.jsonl"
    with open(chunk_file, "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"  [OK] chunks.jsonl: {len(all_chunks)} chunks")

    # Export graph_edges.json
    edge_file = GOLD_DIR / "graph_edges.json"
    edge_file.write_text(json.dumps(all_edges, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [OK] graph_edges.json: {len(all_edges)} cạnh")

    # Export ColPali training pairs (chunk text + table image)
    colpali_pairs = [
        {"query": c["context_path"] + ": " + c["content"][:100],
         "image_path": c["table_image"]}
        for c in all_chunks
        if c["type"] == "table" and c.get("table_image")
    ]
    cp_file = GOLD_DIR / "colpali_table_pairs.jsonl"
    with open(cp_file, "w", encoding="utf-8") as f:
        for p in colpali_pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"  [OK] colpali_table_pairs.jsonl: {len(colpali_pairs)} cặp ảnh bảng")

    # Summary
    print(f"""
[GOLD SUMMARY]
  - Text chunks (→ Qdrant):       {len(all_chunks)}
  - Graph edges (→ KG):           {len(all_edges)}
  - ColPali table pairs (→ Train):{len(colpali_pairs)}
  - Files: {GOLD_DIR}/
    """)

if __name__ == "__main__":
    main()
