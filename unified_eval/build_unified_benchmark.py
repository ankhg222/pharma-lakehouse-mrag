# -*- coding: utf-8 -*-
"""
Gộp toàn bộ tập đánh giá rời rạc thành 1 file duy nhất: unified_benchmark.jsonl (548 bản ghi)
- 200 bản ghi Text IR / GraphRAG / DSPy / LlamaIndex (nhúng sẵn trường split: train/dev/test)
- 348 bản ghi Image Retrieval Crop Hit 3 tầng (Tier 1 Exact / Tier 2 Typo / Tier 3 Semantic)
Giữ nguyên 100% nội dung và seed=42 như các script gốc.
"""
import json
import os
import random
import unicodedata

BASE_DATA = r"E:\TLCN\RAG\data"
EVAL_200_PATH = os.path.join(BASE_DATA, "eval_dataset.json")
SPLITS_200_PATH = os.path.join(BASE_DATA, "dspy_splits_200.json")
IMAGE_PAIRS_PATH = os.path.join(BASE_DATA, "gold", "train_image_retrieval_pairs.json")
OUT_PATH = r"E:\TLCN\RAG\unified_eval\unified_benchmark.jsonl"


def strip_accents(text: str) -> str:
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return text.replace("đ", "d").replace("Đ", "D")


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    records = []

    # 1. Load 200 Text / GraphRAG / DSPy / LlamaIndex items + splits
    with open(EVAL_200_PATH, "r", encoding="utf-8-sig") as f:
        eval_200 = json.load(f)
    with open(SPLITS_200_PATH, "r", encoding="utf-8") as f:
        splits_raw = json.load(f)["splits"]

    id_to_split = {}
    for sp_name, id_list in splits_raw.items():
        for qid in id_list:
            id_to_split[qid] = sp_name

    for item in eval_200:
        qid = item["id"]
        records.append({
            "sample_id": qid,
            "benchmark_type": "text_graph_rag",
            "split": id_to_split.get(qid, "train"),
            "tier": None,
            "intent": item.get("type"),
            "drug_entity": item.get("drug_entity"),
            "patient_condition": item.get("patient_condition"),
            "expected_action": item.get("expected_action", "RETRIEVE"),
            "query": item["question"],
            "ground_truth": {
                "relevant_keywords": item.get("relevant_docs", []),
                "target_crop": None,
                "target_page": None,
            },
        })

    # 2. Load 348 Image Retrieval 3-Tier items (exact seed=42 logic from eval_image_retrieval_real_v3.py)
    with open(IMAGE_PAIRS_PATH, "r", encoding="utf-8") as f:
        pairs_data = json.load(f)
    val_samples = pairs_data.get("val_samples", [])

    random.seed(42)
    img_idx = 0

    # Tier 1: 174 Exact
    for s in val_samples[:174]:
        img_idx += 1
        records.append({
            "sample_id": f"IMG_{img_idx:03d}",
            "benchmark_type": "image_crop",
            "split": "test",
            "tier": "Tier 1 (Exact)",
            "intent": "Truy_xuat_anh",
            "drug_entity": s.get("matched_oov_term") or None,
            "patient_condition": None,
            "expected_action": "RETRIEVE_IMAGE",
            "query": s["query"],
            "ground_truth": {
                "relevant_keywords": [],
                "target_crop": s["target_crop_file"],
                "target_page": s["target_page"],
            },
        })

    # Tier 2: 87 Typo / Diacritic
    for s in val_samples[174:174 + 87]:
        img_idx += 1
        q_raw = s["query"]
        term = s.get("matched_oov_term", "")
        coin = random.random()
        if coin < 0.5:
            noisy_q = strip_accents(q_raw)
        else:
            if len(term) > 4:
                typo_term = term[:-1] if random.random() < 0.5 else term + "e"
                noisy_q = q_raw.replace(term.capitalize(), typo_term).replace(term, typo_term)
            else:
                noisy_q = strip_accents(q_raw)
        records.append({
            "sample_id": f"IMG_{img_idx:03d}",
            "benchmark_type": "image_crop",
            "split": "test",
            "tier": "Tier 2 (Typo/Noise)",
            "intent": "Truy_xuat_anh",
            "drug_entity": term or None,
            "patient_condition": None,
            "expected_action": "RETRIEVE_IMAGE",
            "query": noisy_q,
            "ground_truth": {
                "relevant_keywords": [],
                "target_crop": s["target_crop_file"],
                "target_page": s["target_page"],
            },
        })

    # Tier 3: 87 Semantic (no drug name)
    for s in val_samples[174 + 87:]:
        img_idx += 1
        q_raw = s["query"]
        term = s.get("matched_oov_term", "")
        topic = s.get("topic", "chuyên luận thuốc")
        conceptual_q = q_raw.replace(term.capitalize(), topic).replace(term, topic)
        records.append({
            "sample_id": f"IMG_{img_idx:03d}",
            "benchmark_type": "image_crop",
            "split": "test",
            "tier": "Tier 3 (Semantic)",
            "intent": "Truy_xuat_anh",
            "drug_entity": term or None,
            "patient_condition": None,
            "expected_action": "RETRIEVE_IMAGE",
            "query": conceptual_q,
            "ground_truth": {
                "relevant_keywords": [],
                "target_crop": s["target_crop_file"],
                "target_page": s["target_page"],
            },
        })

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n_txt = sum(1 for r in records if r["benchmark_type"] == "text_graph_rag")
    n_img = sum(1 for r in records if r["benchmark_type"] == "image_crop")
    print(f"Created {OUT_PATH}: total={len(records)} (text_graph_rag={n_txt}, image_crop={n_img})")


if __name__ == "__main__":
    main()
