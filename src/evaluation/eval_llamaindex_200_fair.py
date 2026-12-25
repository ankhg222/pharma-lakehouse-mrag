# -*- coding: utf-8 -*-
"""
ĐỐI CHUẨN CÔNG BẰNG TRỌN BỘ 200 CÂU (200 CÂU CHUẨN + 200 CÂU LỖI/BỎ DẤU):
LlamaIndex 0.14.26 (BM25Retriever, Qdrant Dense, QueryFusionRetriever RRF)
vs. Lõi tự xây (Routed Adaptive Hybrid)
- Đọc từ 1 nguồn duy nhất: unified_eval/unified_benchmark.jsonl (200 câu text_graph_rag)
- Cùng kho 202.910 đoạn Silver Parquet + Qdrant Server live (localhost:6333)
- Cùng tiêu chí chấm Strict Relevance (nDCG@10, Recall@10, Độ trễ ms)
- Ghi rõ kết quả cả 200 câu lẫn tập con 50 câu Test vào data/llamaindex_baseline_200.json
"""
import glob
import io
import json
import math
import string
import sys
import unicodedata
import warnings
from pathlib import Path
from time import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

import llama_index.core
from llama_index.core.llms.mock import MockLLM
from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

warnings.filterwarnings("ignore")

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE_DIR = Path(r"E:\TLCN\RAG")
DATA_DIR = BASE_DIR / "data"
UNIFIED_DIR = BASE_DIR / "unified_eval"
sys.path.insert(0, str(UNIFIED_DIR))
from unified_loader import load_text_graph_eval

OUT_JSON = DATA_DIR / "llamaindex_baseline_200.json"
EMBED_MODEL_PATH = r"E:\TLCN\RAG\bge-m3-med-vi"
QDRANT_URL = "http://localhost:6333"
COLLECTION_TEXT = "medical_docs"
K = 10


def strip_accents(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def clean_text_for_bm25(text: str) -> List[str]:
    text_clean = text.lower()
    for p in string.punctuation:
        text_clean = text_clean.replace(p, " ")
    return [w for w in text_clean.split() if w]


def is_relevant_strict(payload: dict, relevant_keywords: list) -> bool:
    content = payload.get("content") or payload.get("text", "")
    text_fields = " ".join([
        str(content),
        str(payload.get("chunk_id", "")),
        str(payload.get("file_name", "")),
        str(payload.get("source_name", "")),
        str(payload.get("source_title", "")),
        str(payload.get("context_path", "")),
        str(payload.get("drug_name", "")),
    ]).lower()
    return all(kw.lower() in text_fields for kw in relevant_keywords)


def calc_recall_at_k(rel: list) -> float:
    return min(sum(rel[:K]), 1.0)


def calc_ndcg_at_k(rel: list) -> float:
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel[:K]))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(sum(rel), K)))
    return dcg / idcg if idcg > 0 else 0.0


def compute_adaptive_alpha(bm25_top_scores: list) -> float:
    if len(bm25_top_scores) < 5 or bm25_top_scores[0] <= 1e-6:
        return 0.5
    s1 = bm25_top_scores[0]
    s5 = bm25_top_scores[min(4, len(bm25_top_scores) - 1)]
    margin = (s1 - s5) / s1
    alpha = 0.5 + 0.35 * math.tanh(2.5 * (margin - 0.25))
    return float(np.clip(alpha, 0.20, 0.85))


def classify_route_accent_aware(q: str, use_unaccented_fallback: bool = True) -> str:
    """Định tuyến ý định hỗ trợ cả câu chuẩn có dấu và câu bỏ dấu (tương đương lớp dự phòng DSPy)."""
    ql = q.lower()
    q_norm = strip_accents(ql) if use_unaccented_fallback else ql
    if any(k in ql for k in ["tương tác", "uống chung", "dùng cùng", "kết hợp", "phối hợp", "uống với", "ảnh hưởng"]) or (
        use_unaccented_fallback and any(k in q_norm for k in ["tuong tac", "uong chung", "dung cung", "ket hop", "phoi hop", "uong voi", "anh huong"])
    ):
        return "HYBRID"
    if any(k in ql for k in ["liều", "uống bao nhiêu", "hàm lượng", "cách dùng", "uống như thế nào"]) or (
        use_unaccented_fallback and any(k in q_norm for k in ["lieu", "uong bao nhieu", "ham luong", "cach dung", "uong nhu the nao"])
    ):
        return "DENSE"
    if any(k in ql for k in ["tác dụng phụ", "phản ứng phụ", "ngộ độc", "độc tính", "dị ứng", "tai biến"]) or (
        use_unaccented_fallback and any(k in q_norm for k in ["tac dung phu", "phan ung phu", "ngo doc", "doc tinh", "di ung", "tai bien"])
    ):
        return "DENSE"
    if any(k in ql for k in ["chống chỉ định", "không được dùng", "cấm dùng", "không nên dùng"]) or (
        use_unaccented_fallback and any(k in q_norm for k in ["chong chi dinh", "khong duoc dung", "cam dung", "khong nen dung"])
    ):
        return "LEXICAL"
    if any(k in ql for k in ["chỉ định", "điều trị những bệnh", "điều trị bệnh gì", "chữa bệnh", "công dụng"]) or (
        use_unaccented_fallback and any(k in q_norm for k in ["chi dinh", "dieu tri nhung benh", "dieu tri benh gi", "chua benh", "cong dung"])
    ):
        return "LEXICAL"
    return "HYBRID"


class SilverBM25Retriever(BaseRetriever):
    def __init__(self, bm25: BM25Okapi, payloads: List[Dict[str, Any]], top_k: int = 20):
        super().__init__()
        self._bm25 = bm25
        self._payloads = payloads
        self._top_k = top_k

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        tokens = clean_text_for_bm25(query_bundle.query_str)
        scores = self._bm25.get_scores(tokens)
        top_idx = np.argpartition(scores, -self._top_k)[-self._top_k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        nodes = []
        for idx in top_idx:
            p = self._payloads[int(idx)]
            node = TextNode(id_=str(p["chunk_id"]), text=p["content"], metadata=p)
            nodes.append(NodeWithScore(node=node, score=float(scores[int(idx)])))
        return nodes


class QdrantLiveDenseRetriever(BaseRetriever):
    def __init__(self, client: QdrantClient, model: SentenceTransformer, top_k: int = 20):
        super().__init__()
        self._client = client
        self._model = model
        self._top_k = top_k

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        q_emb = self._model.encode(query_bundle.query_str, normalize_embeddings=True).tolist()
        hits = self._client.query_points(collection_name=COLLECTION_TEXT, query=q_emb, limit=self._top_k).points
        nodes = []
        for h in hits:
            p = dict(h.payload or {})
            cid = str(p.get("chunk_id") or p.get("file_name") or h.id)
            p["chunk_id"] = cid
            node = TextNode(id_=cid, text=str(p.get("content") or p.get("text") or ""), metadata=p)
            nodes.append(NodeWithScore(node=node, score=float(h.score)))
        return nodes


def run_scenario(name: str, items: list, bm25_ret, dense_ret, llama_fusion, unaccented: bool = False) -> dict:
    methods = [
        "llamaindex_bm25",
        "llamaindex_dense",
        "llamaindex_query_fusion_rrf",
        "custom_routed_adaptive_hybrid",
    ]
    per_item = []
    agg_all = {m: {"ndcg": [], "recall": [], "lat": []} for m in methods}
    agg_test50 = {m: {"ndcg": [], "recall": [], "lat": []} for m in methods}

    print(f"\n>> Đang chạy kịch bản [{name}] trên {len(items)} câu (unaccented={unaccented})...")
    for idx, item in enumerate(items, 1):
        q = strip_accents(item["question"]) if unaccented else item["question"]
        grd = item["relevant_docs"]
        is_t50 = item.get("split") == "test"

        # 1. LlamaIndex BM25
        t0 = time()
        bm_nodes = bm25_ret.retrieve(q)
        dt_bm = (time() - t0) * 1000
        rel_bm = [1 if is_relevant_strict(n.node.metadata, grd) else 0 for n in bm_nodes[:K]]

        # 2. LlamaIndex Dense (Qdrant BGE-M3)
        t0 = time()
        dn_nodes = dense_ret.retrieve(q)
        dt_dn = (time() - t0) * 1000
        rel_dn = [1 if is_relevant_strict(n.node.metadata, grd) else 0 for n in dn_nodes[:K]]

        # 3. LlamaIndex QueryFusionRetriever (RRF)
        t0 = time()
        qf_nodes = llama_fusion.retrieve(q)
        dt_qf = (time() - t0) * 1000
        rel_qf = [1 if is_relevant_strict(n.node.metadata, grd) else 0 for n in qf_nodes[:K]]

        # 4. Custom Routed Adaptive Hybrid (reuses exact branch timings cleanly)
        route = classify_route_accent_aware(q, use_unaccented_fallback=True)
        if route == "LEXICAL":
            c_nodes, dt_c = bm_nodes[:K], dt_bm
        elif route == "DENSE":
            c_nodes, dt_c = dn_nodes[:K], dt_dn
        else:
            t_fus = time()
            alpha = compute_adaptive_alpha([n.score or 0.0 for n in bm_nodes[:5]])
            scores_map: Dict[str, float] = {}
            meta_map: Dict[str, NodeWithScore] = {}
            for r, n in enumerate(bm_nodes):
                cid = n.node.id_
                scores_map[cid] = scores_map.get(cid, 0.0) + alpha / (20.0 + r + 1)
                meta_map[cid] = n
            for r, n in enumerate(dn_nodes):
                cid = n.node.id_
                scores_map[cid] = scores_map.get(cid, 0.0) + (1.0 - alpha) / (60.0 + r + 1)
                if cid not in meta_map:
                    meta_map[cid] = n
            ranked_ids = sorted(scores_map.keys(), key=lambda x: scores_map[x], reverse=True)[:K]
            c_nodes = [meta_map[cid] for cid in ranked_ids]
            dt_c = dt_bm + dt_dn + (time() - t_fus) * 1000
        rel_c = [1 if is_relevant_strict(n.node.metadata, grd) else 0 for n in c_nodes[:K]]

        vals = {
            "llamaindex_bm25": (calc_ndcg_at_k(rel_bm), calc_recall_at_k(rel_bm), dt_bm),
            "llamaindex_dense": (calc_ndcg_at_k(rel_dn), calc_recall_at_k(rel_dn), dt_dn),
            "llamaindex_query_fusion_rrf": (calc_ndcg_at_k(rel_qf), calc_recall_at_k(rel_qf), dt_qf),
            "custom_routed_adaptive_hybrid": (calc_ndcg_at_k(rel_c), calc_recall_at_k(rel_c), dt_c),
        }
        for m, (nd, rc, lt) in vals.items():
            agg_all[m]["ndcg"].append(nd)
            agg_all[m]["recall"].append(rc)
            agg_all[m]["lat"].append(lt)
            if is_t50:
                agg_test50[m]["ndcg"].append(nd)
                agg_test50[m]["recall"].append(rc)
                agg_test50[m]["lat"].append(lt)

        per_item.append({"id": item["id"], "split": item.get("split"), "route": route, "ndcg": {m: round(vals[m][0], 4) for m in methods}})
        if idx % 40 == 0 or idx == len(items):
            print(f"   [{idx:03d}/{len(items)}] Custom nDCG={np.mean(agg_all['custom_routed_adaptive_hybrid']['ndcg']):.4f} | LI RRF={np.mean(agg_all['llamaindex_query_fusion_rrf']['ndcg']):.4f}")

    def summarize(agg):
        return {
            m: {
                "ndcg_at_10": round(float(np.mean(agg[m]["ndcg"])), 4),
                "recall_at_10": round(float(np.mean(agg[m]["recall"])), 4),
                "avg_latency_ms": round(float(np.mean(agg[m]["lat"])), 1),
            }
            for m in methods
        }

    return {"full_200": summarize(agg_all), "test_50": summarize(agg_test50), "n_queries": len(items)}


def main():
    print("=" * 98)
    print("ĐỐI CHUẨN CÔNG BẰNG 200 CÂU (CHUẨN + BỎ DẤU): LLAMAINDEX 0.14.26 VS LÕI TỰ XÂY")
    print("=" * 98)
    items = load_text_graph_eval()
    print(f">> Nạp {len(items)} câu từ unified_eval/unified_benchmark.jsonl")

    qdrant_client = QdrantClient(url=QDRANT_URL, timeout=30)
    info = qdrant_client.get_collection(COLLECTION_TEXT)
    print(f">> Kết nối Qdrant Server live ({QDRANT_URL}): {info.points_count:,} vectors.")

    dense_model = SentenceTransformer(EMBED_MODEL_PATH, device="cpu")

    print(">> Đang nạp chỉ mục BM25 từ 41 tệp Silver Parquet...")
    bm25_corpus, payloads = [], []
    for fpath in sorted(glob.glob(str(DATA_DIR / "silver" / "text" / "*.parquet"))):
        df = pd.read_parquet(fpath)
        for _, row in df.iterrows():
            text = str(row.get("content", ""))
            bm25_corpus.append(clean_text_for_bm25(text))
            payloads.append({
                "chunk_id": str(row.get("chunk_id", "")),
                "content": text,
                "source_name": str(row.get("source_name", "")),
                "source_title": str(row.get("source_title", "")),
                "context_path": str(row.get("context_path", "")),
                "drug_name": str(row.get("drug_name", "")),
            })
    bm25 = BM25Okapi(bm25_corpus)
    print(f">> Đã nạp BM25: {len(payloads):,} chunks.")

    bm25_ret = SilverBM25Retriever(bm25=bm25, payloads=payloads, top_k=20)
    dense_ret = QdrantLiveDenseRetriever(client=qdrant_client, model=dense_model, top_k=20)
    llama_fusion = QueryFusionRetriever(
        retrievers=[bm25_ret, dense_ret],
        similarity_top_k=K,
        num_queries=1,
        mode="reciprocal_rerank",
        use_async=False,
        llm=MockLLM(),
    )

    clean_res = run_scenario("200 câu tiếng Việt chuẩn", items, bm25_ret, dense_ret, llama_fusion, unaccented=False)
    unacc_res = run_scenario("200 câu lỗi / bỏ dấu tiếng Việt", items, bm25_ret, dense_ret, llama_fusion, unaccented=True)

    out = {
        "llama_index_version": getattr(llama_index.core, "__version__", "unknown"),
        "qdrant_points": info.points_count,
        "silver_chunks": len(payloads),
        "clean_200": clean_res,
        "unaccented_200": unacc_res,
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Đã lưu log đầy đủ tại: {OUT_JSON}")
    print("\n--- TÓM TẮT 200 CÂU CHUẨN ---")
    for m, v in clean_res["full_200"].items():
        print(f"  {m:32s}: nDCG@10={v['ndcg_at_10']:.4f} | Recall@10={v['recall_at_10']:.4f} | Latency={v['avg_latency_ms']:.1f} ms")
    print("\n--- TÓM TẮT 200 CÂU BỎ DẤU (STRESS TEST) ---")
    for m, v in unacc_res["full_200"].items():
        print(f"  {m:32s}: nDCG@10={v['ndcg_at_10']:.4f} | Recall@10={v['recall_at_10']:.4f} | Latency={v['avg_latency_ms']:.1f} ms")


if __name__ == "__main__":
    main()
