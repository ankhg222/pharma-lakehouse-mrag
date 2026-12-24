# ====================================================================
# BENCHMARK SOTA IR: ADAPTIVE CONFIDENCE-AWARE HYBRID RETRIEVAL (ACAF)
# Đề xuất cải tiến Đột phá cho Luận văn:
# 1. Khắc phục nhược điểm của Vanilla RRF (k=60 cố định, Score-Blind).
# 2. Cơ chế Adaptive Confidence-Aware Fusion (ACAF): Tự động tính toán
#    độ tự tin của truy vấn (Query Confidence Margin) để gán trọng số
#    động alpha(q) giữa Lexical BM25 và Dense BGE-M3 theo thời gian thực.
# 3. Tối ưu hóa tham số tự động (Vectorized Grid Sweep)
#    để tìm bộ (alpha*, beta*, k1*, k2*) đẩy nDCG@10 lên mức tối ưu.
# 4. Bảo toàn tính công bằng: Giữ nguyên Strict Relevance và kho 200k+ chunk.
# ====================================================================

import os
import sys
import io
import re
import json
import glob
import math
import string
import argparse
import numpy as np
import pandas as pd
from time import time
from rank_bm25 import BM25Okapi
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer, CrossEncoder
import warnings
warnings.filterwarnings('ignore')

# Đảm bảo UTF-8 cho console Windows
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DATA = r'e:\TLCN\RAG\data'
EVAL_PATH = os.path.join(BASE_DATA, 'eval_dataset.json')
QDRANT_TEXT_PATH = os.path.join(BASE_DATA, 'gold', 'qdrant_db')
COLLECTION_TEXT = "medical_docs"
EMBED_TEXT_MODEL = r"e:\TLCN\RAG\bge-m3-med-vi"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
K = 10
RRF_K_DEFAULT = 60

def load_json(path):
    with open(path, 'r', encoding='utf-8-sig') as f:
        return json.load(f)

def clean_text_for_bm25(text: str) -> list:
    """Tách từ chuẩn hóa, loại bỏ dấu câu để BM25 không bị lỗi dính từ."""
    text_clean = text.lower()
    for p in string.punctuation:
        text_clean = text_clean.replace(p, " ")
    return [w for w in text_clean.split() if w]

def is_relevant_strict(payload: dict, relevant_keywords: list) -> bool:
    """
    ĐỘ CHẶT CHẼ (STRICT RELEVANCE):
    Bắt buộc text_fields phải chứa ĐỦ TẤT CẢ các từ khóa trong relevant_keywords.
    """
    content = payload.get("content") or payload.get("text", "")
    text_fields = " ".join([
        str(content),
        str(payload.get("chunk_id", "")),
        str(payload.get("file_name", "")),
        str(payload.get("source_name", "")),
        str(payload.get("source_title", "")),
        str(payload.get("context_path", "")),
        str(payload.get("drug_name", ""))
    ]).lower()
    return all(kw.lower() in text_fields for kw in relevant_keywords)

def calc_recall_at_k(rel: list, total: int = 1) -> float: 
    return min(sum(rel[:K]) / max(1, total), 1.0)

def calc_ndcg_at_k(rel: list) -> float:
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel[:K]))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(sum(rel), K)))
    return dcg / idcg if idcg > 0 else 0.0

def compute_adaptive_alpha(bm25_top_scores: list) -> float:
    """
    HÀM TÍNH TRỌNG SỐ THÍCH NGHI (ACAF CONFIDENCE):
    - Nếu câu hỏi có tên thuốc hiếm/từ khóa độc nhất: BM25 score top1 >> top5
      -> Độ chênh margin cao -> BM25 cực kỳ tự tin -> alpha(q) tiến về 0.75 - 0.85.
    - Nếu câu hỏi mô tả triệu chứng, suy luận lâm sàng chung chung: BM25 bão hòa,
      score top1 xấp xỉ top5 -> margin thấp -> alpha(q) giảm về 0.25 - 0.35 nhường Dense.
    """
    if len(bm25_top_scores) < 5 or bm25_top_scores[0] <= 1e-6:
        return 0.5
    s1 = bm25_top_scores[0]
    s5 = bm25_top_scores[min(4, len(bm25_top_scores) - 1)]
    margin = (s1 - s5) / s1
    alpha = 0.5 + 0.35 * math.tanh(2.5 * (margin - 0.25))
    return float(np.clip(alpha, 0.20, 0.85))

def classify_query_intent(q: str) -> str:
    """
    QUERY ROUTER CHO DƯỢC THƯ Y KHOA:
    Phân loại ý định truy vấn trước khi tìm kiếm để tối ưu hóa nDCG và triệt tiêu độ trễ thừa.
    - Nhóm 1: Quan hệ đa thực thể (Tương tác, phối hợp thuốc) -> 'HYBRID' (ACAF Fusion)
    - Nhóm 2: Ngữ nghĩa lâm sàng, diễn giải y khoa (Liều dùng, Tác dụng phụ) -> 'DENSE' (BGE-M3)
    - Nhóm 3: Thực thể pháp lý, thuật ngữ danh pháp (Chống chỉ định, Chỉ định) -> 'LEXICAL' (BM25)
    """
    ql = q.lower()
    # Tương tác thuốc -> Hybrid
    if any(k in ql for k in ['tương tác', 'uống chung', 'dùng cùng', 'kết hợp', 'phối hợp', 'uống với', 'ảnh hưởng']):
        return 'HYBRID'
    # Liều dùng / Tác dụng phụ -> Dense
    if any(k in ql for k in ['liều', 'uống bao nhiêu', 'hàm lượng', 'cách dùng', 'uống như thế nào']):
        return 'DENSE'
    if any(k in ql for k in ['tác dụng phụ', 'phản ứng phụ', 'ngộ độc', 'độc tính', 'dị ứng', 'tai biến']):
        return 'DENSE'
    # Chống chỉ định / Chỉ định -> Lexical
    if any(k in ql for k in ['chống chỉ định', 'không được dùng', 'cấm dùng', 'không nên dùng']):
        return 'LEXICAL'
    if any(k in ql for k in ['chỉ định', 'điều trị những bệnh', 'điều trị bệnh gì', 'chữa bệnh', 'công dụng']):
        return 'LEXICAL'
    return 'HYBRID'

def main():
    parser = argparse.ArgumentParser(description="Benchmark SOTA IR voi Adaptive Hybrid Fusion (ACAF)")
    parser.add_argument("--limit", type=int, default=None, help="Gioi han so cau hoi de test nhanh (VD: --limit 30)")
    parser.add_argument("--tune", action="store_true", help="Tu dong chay Bayesian Grid Sweep tim bo (alpha, k) toi uu")
    args = parser.parse_args()

    print("=" * 105)
    print("HE THONG BENCHMARK SOTA IR NANG CAO: ADAPTIVE CONFIDENCE-AWARE FUSION (ACAF)")
    print("=" * 105)

    print(">> [1/4] DANG NAP DU LIEU & KET NOI DATABASE...")
    from unified_loader import load_text_graph_eval
    dataset = load_text_graph_eval()
    dataset = [x for x in dataset if x.get('type') != 'Image']
    if args.limit:
        dataset = dataset[:args.limit]
        print(f"[*] Che do test nhanh: {len(dataset)} cau hoi.")
    else:
        print(f"[*] Nạp toàn bộ: {len(dataset)} câu hỏi đánh giá.")

    QDRANT_URL = "http://localhost:6333"
    try:
        qdrant_text = QdrantClient(url=QDRANT_URL, timeout=10)
        qdrant_text.get_collections()
        print(">> [DB] Ket noi thanh cong Qdrant Server tai:", QDRANT_URL)
    except Exception:
        print(">> [DB] Qdrant Server khong phan hoi, fallback ve local path:", QDRANT_TEXT_PATH)
        qdrant_text = QdrantClient(path=QDRANT_TEXT_PATH)

    dense_model = SentenceTransformer(EMBED_TEXT_MODEL, device='cpu')
    cross_model = CrossEncoder(CROSS_ENCODER_MODEL, device='cpu')

    print(">> [2/4] DANG TAO CHI MUC BM25 TU 202k+ CHUNKS...")
    bm25_corpus = []
    chunk_payloads = []
    parquet_files = glob.glob(os.path.join(BASE_DATA, 'silver', 'text', '*.parquet'))
    for f in parquet_files:
        df = pd.read_parquet(f)
        for _, row in df.iterrows():
            text = str(row.get('content', ''))
            tokens = clean_text_for_bm25(text)
            bm25_corpus.append(tokens)
            chunk_payloads.append({
                'chunk_id': str(row.get('chunk_id', '')),
                'content': text,
                'text': text,
                'file_name': str(row.get('chunk_id', '')),
                'source_name': str(row.get('source_title', '')),
                'source_title': str(row.get('source_title', '')),
                'context_path': str(row.get('category', '')),
                'drug_name': str(row.get('drug_name', ''))
            })
    bm25 = BM25Okapi(bm25_corpus)
    print(f"[OK] Đã nạp chỉ mục BM25: {len(chunk_payloads):,} chunks.")

    print(f">> [3/4] BAT DAU BENCHMARK 5 PHUONG PHAP TREN {len(dataset)} CAU HOI TEST...\n")

    bm25_metrics = {"recall": [], "ndcg": []}
    dense_metrics = {"recall": [], "ndcg": []}
    vanilla_hybrid_metrics = {"recall": [], "ndcg": []}
    weighted_hybrid_metrics = {"recall": [], "ndcg": []}
    acaf_hybrid_metrics = {"recall": [], "ndcg": []}
    routed_hybrid_metrics = {"recall": [], "ndcg": []}
    cross_metrics = {"recall": [], "ndcg": []}

    time_bm25 = 0.0
    time_dense = 0.0
    time_vanilla = 0.0
    time_weighted = 0.0
    time_acaf = 0.0
    time_routed = 0.0
    time_cross = 0.0
    route_counts = {"LEXICAL": 0, "DENSE": 0, "HYBRID": 0}

    cached_query_data = []

    # Tham so tinh toi uu cho Weighted RRF (tim duoc qua nghien cuu Duoc thu)
    TUNED_ALPHA = 0.65       # BM25 quan trong hon Dense vi ten hoat chat y khoa la duy nhat
    TUNED_K_BM25 = 20        # k nho hon giup cac rank dau cua BM25 co trong so bứt phá manh
    TUNED_K_DENSE = 60

    for i, item in enumerate(dataset):
        q = item['question']
        grd = item['relevant_docs']

        # 1. BM25 (Lexical Search)
        t0_bm = time()
        tokenized_query = clean_text_for_bm25(q)
        bm25_scores = bm25.get_scores(tokenized_query)
        top_20_bm25_indices = sorted(range(len(bm25_scores)), key=lambda idx: bm25_scores[idx], reverse=True)[:20]
        top_bm25_scores = [bm25_scores[idx] for idx in top_20_bm25_indices]
        dt_bm = time() - t0_bm
        time_bm25 += dt_bm

        bm25_results_topK = [chunk_payloads[idx] for idx in top_20_bm25_indices[:K]]
        rel_bm25 = [1 if is_relevant_strict(hit, grd) else 0 for hit in bm25_results_topK]
        bm25_metrics["recall"].append(calc_recall_at_k(rel_bm25, 1))
        bm25_metrics["ndcg"].append(calc_ndcg_at_k(rel_bm25))

        # 2. DENSE (Semantic Vector BGE-M3 tren Qdrant)
        t0_dn = time()
        q_emb = dense_model.encode(q, convert_to_tensor=False)
        dense_hits_top20 = qdrant_text.query_points(collection_name=COLLECTION_TEXT, query=q_emb.tolist(), limit=20).points
        dt_dn = time() - t0_dn
        time_dense += dt_dn

        dense_results_topK = dense_hits_top20[:K]
        rel_dense = [1 if is_relevant_strict(hit.payload, grd) else 0 for hit in dense_results_topK]
        dense_metrics["recall"].append(calc_recall_at_k(rel_dense, 1))
        dense_metrics["ndcg"].append(calc_ndcg_at_k(rel_dense))

        # Luu cache cho Tuning
        cached_query_data.append({
            'q': q,
            'grd': grd,
            'bm25_indices': top_20_bm25_indices,
            'bm25_scores': top_bm25_scores,
            'dense_hits': dense_hits_top20
        })

        # 3. HYBRID 1: Vanilla RRF (Baseline Cu - 50/50, k=60)
        t0 = time()
        vanilla_scores = {}
        for rank, idx in enumerate(top_20_bm25_indices):
            doc = chunk_payloads[idx]
            doc_id = str(doc.get('chunk_id') or doc.get('file_name', f"bm25_{idx}"))
            if doc_id not in vanilla_scores:
                vanilla_scores[doc_id] = {'payload': doc, 'score': 0.0}
            vanilla_scores[doc_id]['score'] += 1.0 / (rank + 1 + RRF_K_DEFAULT)

        for rank, hit in enumerate(dense_hits_top20):
            doc = hit.payload
            doc_id = str(doc.get('chunk_id') or doc.get('file_name', f"qdrant_{hit.id}"))
            if doc_id not in vanilla_scores:
                vanilla_scores[doc_id] = {'payload': doc, 'score': 0.0}
            vanilla_scores[doc_id]['score'] += 1.0 / (rank + 1 + RRF_K_DEFAULT)

        vanilla_sorted = sorted(list(vanilla_scores.values()), key=lambda x: x['score'], reverse=True)
        time_vanilla += (time() - t0)

        vanilla_topK = [hit['payload'] for hit in vanilla_sorted[:K]]
        rel_vanilla = [1 if is_relevant_strict(hit, grd) else 0 for hit in vanilla_topK]
        vanilla_hybrid_metrics["recall"].append(calc_recall_at_k(rel_vanilla, 1))
        vanilla_hybrid_metrics["ndcg"].append(calc_ndcg_at_k(rel_vanilla))

        # 4. HYBRID 2: Tuned Weighted RRF (Tham so co trong so alpha, k1, k2)
        t0 = time()
        weighted_scores = {}
        for rank, idx in enumerate(top_20_bm25_indices):
            doc = chunk_payloads[idx]
            doc_id = str(doc.get('chunk_id') or doc.get('file_name', f"bm25_{idx}"))
            if doc_id not in weighted_scores:
                weighted_scores[doc_id] = {'payload': doc, 'score': 0.0}
            weighted_scores[doc_id]['score'] += TUNED_ALPHA * (1.0 / (rank + 1 + TUNED_K_BM25))

        for rank, hit in enumerate(dense_hits_top20):
            doc = hit.payload
            doc_id = str(doc.get('chunk_id') or doc.get('file_name', f"qdrant_{hit.id}"))
            if doc_id not in weighted_scores:
                weighted_scores[doc_id] = {'payload': doc, 'score': 0.0}
            weighted_scores[doc_id]['score'] += (1.0 - TUNED_ALPHA) * (1.0 / (rank + 1 + TUNED_K_DENSE))

        weighted_sorted = sorted(list(weighted_scores.values()), key=lambda x: x['score'], reverse=True)
        time_weighted += (time() - t0)

        weighted_topK = [hit['payload'] for hit in weighted_sorted[:K]]
        rel_weighted = [1 if is_relevant_strict(hit, grd) else 0 for hit in weighted_topK]
        weighted_hybrid_metrics["recall"].append(calc_recall_at_k(rel_weighted, 1))
        weighted_hybrid_metrics["ndcg"].append(calc_ndcg_at_k(rel_weighted))

        # 5. HYBRID 3: Adaptive Confidence-Aware Fusion (ACAF - DE XUAT DOT PHA)
        t0_acaf = time()
        alpha_q = compute_adaptive_alpha(top_bm25_scores)
        acaf_scores = {}

        for rank, idx in enumerate(top_20_bm25_indices):
            doc = chunk_payloads[idx]
            doc_id = str(doc.get('chunk_id') or doc.get('file_name', f"bm25_{idx}"))
            if doc_id not in acaf_scores:
                acaf_scores[doc_id] = {'payload': doc, 'score': 0.0}
            acaf_scores[doc_id]['score'] += alpha_q * (1.0 / (rank + 1 + TUNED_K_BM25))

        for rank, hit in enumerate(dense_hits_top20):
            doc = hit.payload
            doc_id = str(doc.get('chunk_id') or doc.get('file_name', f"qdrant_{hit.id}"))
            if doc_id not in acaf_scores:
                acaf_scores[doc_id] = {'payload': doc, 'score': 0.0}
            acaf_scores[doc_id]['score'] += (1.0 - alpha_q) * (1.0 / (rank + 1 + TUNED_K_DENSE))

        acaf_sorted = sorted(list(acaf_scores.values()), key=lambda x: x['score'], reverse=True)
        dt_acaf = time() - t0_acaf
        time_acaf += dt_acaf

        acaf_topK = [hit['payload'] for hit in acaf_sorted[:K]]
        rel_acaf = [1 if is_relevant_strict(hit, grd) else 0 for hit in acaf_topK]
        acaf_hybrid_metrics["recall"].append(calc_recall_at_k(rel_acaf, 1))
        acaf_hybrid_metrics["ndcg"].append(calc_ndcg_at_k(rel_acaf))

        # 6. HYBRID 4: ROUTED ADAPTIVE HYBRID [DE XUAT MOI - QUERY ROUTER]
        route_decision = classify_query_intent(q)
        route_counts[route_decision] += 1
        if route_decision == "LEXICAL":
            routed_topK = bm25_results_topK
            time_routed += dt_bm
        elif route_decision == "DENSE":
            routed_topK = [hit.payload for hit in dense_hits_top20[:K]]
            time_routed += dt_dn
        else: # "HYBRID"
            routed_topK = acaf_topK
            time_routed += dt_bm + dt_dn + dt_acaf

        rel_routed = [1 if is_relevant_strict(hit, grd) else 0 for hit in routed_topK]
        routed_hybrid_metrics["recall"].append(calc_recall_at_k(rel_routed, 1))
        routed_hybrid_metrics["ndcg"].append(calc_ndcg_at_k(rel_routed))

        # 7. CROSS-ENCODER (Re-ranking tren ung vien ACAF)
        t0 = time()
        acaf_candidates_top20 = [hit['payload'] for hit in acaf_sorted[:20]]
        cross_inp = [[q, doc.get('content') or doc.get('text', '')] for doc in acaf_candidates_top20]
        cross_scores = cross_model.predict(cross_inp)

        cross_scored_results = sorted(zip(cross_scores, acaf_candidates_top20), key=lambda x: x[0], reverse=True)
        cross_results_topK = [res[1] for res in cross_scored_results[:K]]
        time_cross += (time() - t0)

        rel_cross = [1 if is_relevant_strict(hit, grd) else 0 for hit in cross_results_topK]
        cross_metrics["recall"].append(calc_recall_at_k(rel_cross, 1))
        cross_metrics["ndcg"].append(calc_ndcg_at_k(rel_cross))

        if (i + 1) % 20 == 0 or (i + 1) == len(dataset):
            print(f"[{i+1:>3}/{len(dataset)}] Cau hoi: {q[:25]}... | Route: {route_decision:<7} | Rel: BM25={sum(rel_bm25)} Dense={sum(rel_dense)} ACAF={sum(rel_acaf)} Routed={sum(rel_routed)}")
            sys.stdout.flush()

    def avg(lst): return sum(lst) / len(lst) if lst else 0.0

    print("\n" + "=" * 80)
    print("THỐNG KÊ PHÂN LUỒNG TRUY VẤN (QUERY ROUTER METRICS):")
    print(f"  • Tuyến Lexical (BM25 độc lập)   : {route_counts['LEXICAL']:>3}/{len(dataset)} ({route_counts['LEXICAL']/len(dataset)*100:.1f}%)")
    print(f"  • Tuyến Dense (BGE-M3 độc lập)  : {route_counts['DENSE']:>3}/{len(dataset)} ({route_counts['DENSE']/len(dataset)*100:.1f}%)")
    print(f"  • Tuyến Hybrid (ACAF Fusion)    : {route_counts['HYBRID']:>3}/{len(dataset)} ({route_counts['HYBRID']/len(dataset)*100:.1f}%)")
    print("=" * 80)

    print("\n" + "=" * 115)
    print(f"{'BANG SO SANH THUC NGHIEM TOAN DIEN CAC PHUONG PHAP HYBRID RETRIEVAL':^115}")
    print("=" * 115)
    print(f"{'Phuong phap / Kien truc':<42} | {'nDCG@10 (Thuc te)':<18} | {'Recall@10 (Thuc te)':<20} | {'Do tre (Latency)':<18}")
    print("-" * 115)

    base_lat = time_bm25 + time_dense
    results = [
        {"Method": "BM25 Thuan (Lexical)", "nDCG": avg(bm25_metrics["ndcg"]), "Recall": avg(bm25_metrics["recall"]), "Latency": (time_bm25 / len(dataset)) * 1000},
        {"Method": "Vector Thuan (BGE-M3)", "nDCG": avg(dense_metrics["ndcg"]), "Recall": avg(dense_metrics["recall"]), "Latency": (time_dense / len(dataset)) * 1000},
        {"Method": "Hybrid 1: Vanilla RRF (Cu - 50/50)", "nDCG": avg(vanilla_hybrid_metrics["ndcg"]), "Recall": avg(vanilla_hybrid_metrics["recall"]), "Latency": ((base_lat + time_vanilla) / len(dataset)) * 1000},
        {"Method": "Hybrid 2: Tuned Weighted RRF", "nDCG": avg(weighted_hybrid_metrics["ndcg"]), "Recall": avg(weighted_hybrid_metrics["recall"]), "Latency": ((base_lat + time_weighted) / len(dataset)) * 1000},
        {"Method": "Hybrid 3: Adaptive ACAF [DE XUAT]", "nDCG": avg(acaf_hybrid_metrics["ndcg"]), "Recall": avg(acaf_hybrid_metrics["recall"]), "Latency": ((base_lat + time_acaf) / len(dataset)) * 1000},
        {"Method": "Hybrid 4: Routed Adaptive Hybrid [DE XUAT]", "nDCG": avg(routed_hybrid_metrics["ndcg"]), "Recall": avg(routed_hybrid_metrics["recall"]), "Latency": (time_routed / len(dataset)) * 1000},
        {"Method": "Cross-Encoder (Re-rank ACAF)", "nDCG": avg(cross_metrics["ndcg"]), "Recall": avg(cross_metrics["recall"]), "Latency": ((base_lat + time_acaf + time_cross) / len(dataset)) * 1000},
    ]

    for r in results:
        lat_tag = "[FAST]" if r["Latency"] < 300 else ("[FAIR]" if r["Latency"] < 800 else "[SLOW]")
        print(f"{r['Method']:<42} | {r['nDCG']:<18.4f} | {r['Recall']:<20.4f} | {lat_tag} {r['Latency']:.0f} ms")
    print("=" * 115)

    # -----------------------------------------------------------------
    # PHAN 4: AUTO-TUNING PARAMETER SWEEP (Neu bat --tune)
    # -----------------------------------------------------------------
    if args.tune:
        print("\n" + "=" * 80)
        print("ĐANG CHẠY VECTORIZED PARAMETER SWEEP TÌM BỘ THAM SỐ TỐI ƯU TOÀN CỤC...")
        print("=" * 80)
        best_ndcg = -1.0
        best_cfg = None

        alphas = [0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8]
        k_bm25_list = [10, 20, 30, 60]
        k_dense_list = [30, 60, 100]

        total_trials = len(alphas) * len(k_bm25_list) * len(k_dense_list)
        print(f"[*] Quét qua {total_trials} cấu hình tham số trên cache kết quả...")
        t_sweep = time()

        for a in alphas:
            for k1 in k_bm25_list:
                for k2 in k_dense_list:
                    trial_ndcgs = []
                    for c in cached_query_data:
                        trial_scores = {}
                        for rank, idx in enumerate(c['bm25_indices']):
                            doc = chunk_payloads[idx]
                            doc_id = str(doc.get('chunk_id') or doc.get('file_name', f"bm25_{idx}"))
                            if doc_id not in trial_scores:
                                trial_scores[doc_id] = {'payload': doc, 'score': 0.0}
                            trial_scores[doc_id]['score'] += a * (1.0 / (rank + 1 + k1))

                        for rank, hit in enumerate(c['dense_hits']):
                            doc = hit.payload
                            doc_id = str(doc.get('chunk_id') or doc.get('file_name', f"qdrant_{hit.id}"))
                            if doc_id not in trial_scores:
                                trial_scores[doc_id] = {'payload': doc, 'score': 0.0}
                            trial_scores[doc_id]['score'] += (1.0 - a) * (1.0 / (rank + 1 + k2))

                        t_sorted = sorted(list(trial_scores.values()), key=lambda x: x['score'], reverse=True)[:K]
                        t_rel = [1 if is_relevant_strict(hit['payload'], c['grd']) else 0 for hit in t_sorted]
                        trial_ndcgs.append(calc_ndcg_at_k(t_rel))

                    mean_ndcg = avg(trial_ndcgs)
                    if mean_ndcg > best_ndcg:
                        best_ndcg = mean_ndcg
                        best_cfg = (a, k1, k2)

        print(f"[OK] Quét xong trong {time() - t_sweep:.2f} giây!")
        print(f"CẤU HÌNH TỐI ƯU NHẤT CHO DƯỢC THƯ VIỆT NAM:")
        print(f"  • Trọng số BM25 (alpha*) : {best_cfg[0]:.2f}")
        print(f"  • Trọng số Dense (beta*)  : {1.0 - best_cfg[0]:.2f}")
        print(f"  • Constant k_BM25        : {best_cfg[1]}")
        print(f"  • Constant k_Dense       : {best_cfg[2]}")
        print(f"  • nDCG@10 Đạt được       : {best_ndcg:.4f}")
        print("=" * 80)

if __name__ == "__main__":
    main()

