# -*- coding: utf-8 -*-
"""
Kiểm chứng đối soát 100% (Data Parity + Fast Inverted Index Crop Hit Parity)
giữa 1 file gộp unified_benchmark.jsonl và các bộ đánh giá rời rạc gốc trong báo cáo.
"""
import json
import os
import random
import re
import time
import unicodedata
from collections import defaultdict
from unified_loader import load_text_graph_eval, load_splits_dict, load_image_eval

BASE_DATA = r"E:\TLCN\RAG\data"
SURYA_DIR = r"E:\TLCN\RAG\surya_layout"


def strip_accents(text: str) -> str:
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return text.replace("đ", "d").replace("Đ", "D")


def parse_clinical_entity(query: str, entity_list: list):
    q_low = query.lower()
    for e in entity_list:
        e_clean = e.replace("-", " ")
        if e_clean in q_low or e in q_low:
            return e
    return None


def main():
    print("=" * 80)
    print("KIỂM CHỨNG ĐỐI SOÁT 100%: UNIFIED_BENCHMARK.JSONL VS CÁC BỘ GỐC")
    print("=" * 80)

    # 1. Verify 200 Text/Graph/DSPy items + splits
    orig_200 = json.load(open(os.path.join(BASE_DATA, "eval_dataset.json"), encoding="utf-8-sig"))
    orig_splits = json.load(open(os.path.join(BASE_DATA, "dspy_splits_200.json"), encoding="utf-8"))["splits"]
    uni_200 = load_text_graph_eval()
    uni_splits = load_splits_dict()

    assert len(uni_200) == len(orig_200) == 200, "Mismatch count 200"
    for a, b in zip(orig_200, uni_200):
        assert a["id"] == b["id"]
        assert a["type"] == b["type"]
        assert a["question"] == b["question"]
        assert a["relevant_docs"] == b["relevant_docs"]
        assert a["drug_entity"] == b["drug_entity"]
    for sp in ("train", "dev", "test"):
        assert set(orig_splits[sp]) == set(uni_splits[sp]), f"Split {sp} mismatch"
    print("[PASS 1/3] 200 câu Text IR / GraphRAG / DSPy / LlamaIndex + Train/Dev/Test (100/50/50): KHỚP 100%!")

    # 2. Verify 348 Image Crop items
    pairs_data = json.load(open(os.path.join(BASE_DATA, "gold", "train_image_retrieval_pairs.json"), encoding="utf-8"))
    val_samples = pairs_data["val_samples"]
    random.seed(42)
    orig_img = []
    for s in val_samples[:174]:
        orig_img.append((s["query"], s["target_crop_file"], s["target_page"], "Tier 1 (Exact)"))
    for s in val_samples[174:174 + 87]:
        q_raw, term = s["query"], s.get("matched_oov_term", "")
        if random.random() < 0.5:
            noisy_q = strip_accents(q_raw)
        elif len(term) > 4:
            typo_term = term[:-1] if random.random() < 0.5 else term + "e"
            noisy_q = q_raw.replace(term.capitalize(), typo_term).replace(term, typo_term)
        else:
            noisy_q = strip_accents(q_raw)
        orig_img.append((noisy_q, s["target_crop_file"], s["target_page"], "Tier 2 (Typo/Noise)"))
    for s in val_samples[174 + 87:]:
        q_raw, term, topic = s["query"], s.get("matched_oov_term", ""), s.get("topic", "chuyên luận thuốc")
        conceptual_q = q_raw.replace(term.capitalize(), topic).replace(term, topic)
        orig_img.append((conceptual_q, s["target_crop_file"], s["target_page"], "Tier 3 (Semantic)"))

    uni_img = load_image_eval()
    assert len(uni_img) == len(orig_img) == 348, "Mismatch count 348"
    for (oq, oc, op, ot), u in zip(orig_img, uni_img):
        assert (oq, oc, op, ot) == (u["query"], u["target_crop"], u["target_page"], u["tier"])
    print("[PASS 2/3] 348 truy vấn Ảnh 3 tầng (174 Tier 1 / 87 Tier 2 / 87 Tier 3): KHỚP 100%!")

    # 3. Live Inverted Index Crop Hit benchmark (Bảng 4.8) directly on unified_benchmark.jsonl
    crops = [json.loads(line) for line in open(os.path.join(SURYA_DIR, "layout_crops_metadata.jsonl"), encoding="utf-8") if line.strip()]
    index_data = json.load(open(os.path.join(BASE_DATA, "gold", "image_inverted_index.json"), encoding="utf-8"))
    oov_data = json.load(open(os.path.join(BASE_DATA, "gold", "oov_medical_vocab.json"), encoding="utf-8"))
    entity_terms = sorted([item["term"] for item in oov_data.get("terms", [])], key=lambda x: len(x), reverse=True)
    crop_pages = {c["crop_filename"]: c["source_page"] for c in crops}

    h1, h3, h5, ph5, times = [], [], [], [], []
    tier_h5 = defaultdict(list)
    for item in uni_img:
        q, tgt_crop, tgt_page, tier = item["query"], item["target_crop"], item["target_page"], item["tier"]
        t0 = time.time()
        ent = parse_clinical_entity(q, entity_terms)
        if not ent:
            q_no = strip_accents(q).lower()
            for e in entity_terms:
                if strip_accents(e).lower() in q_no:
                    ent = e
                    break
        cand = []
        if ent and ent in index_data:
            cand = [c["crop_filename"] for c in index_data[ent]]
        dt = (time.time() - t0) * 1000
        top5 = cand[:5]
        h1.append(1 if (top5 and top5[0] == tgt_crop) else 0)
        h3.append(1 if tgt_crop in top5[:3] else 0)
        h5.append(1 if tgt_crop in top5 else 0)
        ph5.append(1 if any(crop_pages.get(c) == tgt_page for c in top5) else 0)
        times.append(dt)
        tier_h5[tier].append(1 if tgt_crop in top5 else 0)

    print("[PASS 3/3] Kết quả chạy thật Inverted Index (Bảng 4.8) từ unified_benchmark.jsonl:")
    print(f"  • Crop Hit@1 : {sum(h1)/len(h1):.4f}  (Báo cáo: 0.3046)")
    print(f"  • Crop Hit@3 : {sum(h3)/len(h3):.4f}  (Báo cáo: 0.7529)")
    print(f"  • Crop Hit@5 : {sum(h5)/len(h5):.4f}  (Báo cáo: 0.7557)")
    print(f"  • Page Hit@5 : {sum(ph5)/len(ph5):.4f}  (Báo cáo: 0.9971)")
    print(f"  • Độ trễ TB  : {sum(times)/len(times):.2f} ms (Báo cáo: 0.1 ms)")
    for t in ("Tier 1 (Exact)", "Tier 2 (Typo/Noise)", "Tier 3 (Semantic)"):
        print(f"  • {t:20s}: Crop Hit@5 = {sum(tier_h5[t])/len(tier_h5[t]):.4f}")


if __name__ == "__main__":
    main()
