# -*- coding: utf-8 -*-
"""
Hàm nạp dùng chung từ 1 file duy nhất unified_benchmark.jsonl cho mọi script đánh giá.
"""
import json
import os

UNIFIED_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "unified_benchmark.jsonl")


def load_all(path: str = UNIFIED_PATH) -> list:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_text_graph_eval(split: str = None, path: str = UNIFIED_PATH) -> list:
    """Trả về danh sách theo đúng schema của eval_dataset.json gốc."""
    out = []
    for r in load_all(path):
        if r.get("benchmark_type") != "text_graph_rag":
            continue
        if split is not None and r.get("split") != split:
            continue
        out.append({
            "id": r["sample_id"],
            "type": r["intent"],
            "question": r["query"],
            "drug_entity": r["drug_entity"],
            "patient_condition": r["patient_condition"],
            "expected_action": r["expected_action"],
            "relevant_docs": r["ground_truth"]["relevant_keywords"],
            "split": r["split"],
        })
    return out


def load_splits_dict(path: str = UNIFIED_PATH) -> dict:
    """Trả về dict {'train': [...], 'dev': [...], 'test': [...]} thay thế dspy_splits_200.json."""
    splits = {"train": [], "dev": [], "test": []}
    for r in load_all(path):
        if r.get("benchmark_type") == "text_graph_rag":
            sp = r.get("split")
            if sp in splits:
                splits[sp].append(r["sample_id"])
    return splits


def load_image_eval(tier: str = None, path: str = UNIFIED_PATH) -> list:
    """Trả về danh sách 348 truy vấn ảnh 3 tầng theo đúng schema của eval_image_retrieval_real_v3.py."""
    out = []
    for r in load_all(path):
        if r.get("benchmark_type") != "image_crop":
            continue
        if tier is not None and r.get("tier") != tier:
            continue
        out.append({
            "sample_id": r["sample_id"],
            "query": r["query"],
            "target_crop": r["ground_truth"]["target_crop"],
            "target_page": r["ground_truth"]["target_page"],
            "tier": r["tier"],
        })
    return out
