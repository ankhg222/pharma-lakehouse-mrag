# ==============================================================================
# ĐỐI CHUẨN ĐỘC LẬP (PHƯƠNG ÁN B): LLAMAINDEX QUERYFUSIONRETRIEVER VS HỆ THỐNG TỰ XÂY
# - Chạy trên CÙNG tập 50 câu Test độc lập (data/dspy_splits_200.json, seed=42)
# - CÙNG 202.910 đoạn văn bản sạch từ 41 tệp Parquet Silver
# - CÙNG Qdrant Server live (http://localhost:6333, collection medical_docs, BGE-M3)
# - CÙNG hàm chấm Strict Relevance (nDCG@10, Recall@10, Latency)
# ==============================================================================

import os
import sys
import io
import glob
import json
import math
import string
import warnings
from time import time
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

import llama_index.core
from llama_index.core.schema import TextNode, NodeWithScore, QueryBundle
from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever
from llama_index.core.llms.mock import MockLLM

warnings.filterwarnings("ignore")

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE_DIR = Path(r"e:\TLCN\RAG")
DATA_DIR = BASE_DIR / "data"
EVAL_PATH = DATA_DIR / "eval_dataset.json"
SPLITS_PATH = DATA_DIR / "dspy_splits_200.json"
OUT_JSON = Path(__file__).resolve().parent / "out_llamaindex_baseline_test50.json"
EMBED_MODEL_PATH = r"e:\TLCN\RAG\bge-m3-med-vi"
QDRANT_URL = "http://localhost:6333"
COLLECTION_TEXT = "medical_docs"
K = 10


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


def classify_query_intent_route(q: str) -> str:
    ql = q.lower()
    if any(k in ql for k in ["tương tác", "uống chung", "dùng cùng", "kết hợp", "phối hợp", "uống với", "ảnh hưởng"]):
        return "HYBRID"
    if any(k in ql for k in ["liều", "uống bao nhiêu", "hàm lượng", "cách dùng", "uống như thế nào"]):
        return "DENSE"
    if any(k in ql for k in ["tác dụng phụ", "phản ứng phụ", "ngộ độc", "độc tính", "dị ứng", "tai biến"]):
        return "DENSE"
    if any(k in ql for k in ["chống chỉ định", "không được dùng", "cấm dùng", "không nên dùng"]):
        return "LEXICAL"
    if any(k in ql for k in ["chỉ định", "điều trị những bệnh", "điều trị bệnh gì", "chữa bệnh", "công dụng"]):
        return "LEXICAL"
    return "HYBRID"


class SilverBM25Retriever(BaseRetriever):
    """LlamaIndex BaseRetriever bọc chỉ mục BM25 trên 202.910 đoạn Silver Parquet."""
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
    """LlamaIndex BaseRetriever truy vấn trực tiếp Qdrant Server (medical_docs, BGE-M3)."""
    def __init__(self, client: QdrantClient, model: SentenceTransformer, top_k: int = 20):
        super().__init__()
        self._client = client
        self._model = model
        self._top_k = top_k

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        q_emb = self._model.encode(query_bundle.query_str, convert_to_tensor=False).tolist()
        hits = self._client.query_points(collection_name=COLLECTION_TEXT, query=q_emb, limit=self._top_k).points
        nodes = []
        for h in hits:
            p = dict(h.payload or {})
            cid = str(p.get("chunk_id") or p.get("file_name") or h.id)
            p["chunk_id"] = cid
            node = TextNode(id_=cid, text=str(p.get("content") or p.get("text") or ""), metadata=p)
            nodes.append(NodeWithScore(node=node, score=float(h.score)))
        return nodes


def main():
    print("=" * 98)
    print("ĐỐI CHUẨN ĐỘC LẬP: LLAMAINDEX QUERYFUSIONRETRIEVER VS HỆ THỐNG TỰ XÂY (50 CÂU TEST ĐỘC LẬP)")
    print(f"llama-index-core version: {getattr(llama_index.core, '__version__', 'installed')}")
    print("=" * 98)

    from unified_loader import load_text_graph_eval
    test_set = load_text_graph_eval(split="test")
    print(f">> [1/4] Đã nạp tập Test độc lập từ unified_benchmark.jsonl: {len(test_set)} câu (seed=42).")

    qdrant_client = QdrantClient(url=QDRANT_URL, timeout=15)
    info = qdrant_client.get_collection(COLLECTION_TEXT)
    print(f">> [DB] Kết nối Qdrant Server live ({QDRANT_URL}): {info.points_count:,} vectors.")

    dense_model = SentenceTransformer(EMBED_MODEL_PATH, device="cpu")

    print(">> [2/4] Đang nạp chỉ mục BM25 từ 41 tệp Parquet Silver...")
    bm25_corpus = []
    payloads = []
    for fpath in glob.glob(str(DATA_DIR / "silver" / "text" / "*.parquet")):
        df = pd.read_parquet(fpath)
        for _, row in df.iterrows():
            text = str(row.get("content", ""))
            bm25_corpus.append(clean_text_for_bm25(text))
            payloads.append({
                "chunk_id": str(row.get("chunk_id", "")),
                "content": text,
                "text": text,
                "file_name": str(row.get("chunk_id", "")),
                "source_name": str(row.get("source_title", "")),
                "source_title": str(row.get("source_title", "")),
                "context_path": str(row.get("category", "")),
                "drug_name": str(row.get("drug_name", "")),
            })
    bm25 = BM25Okapi(bm25_corpus)
    print(f"[OK] Đã nạp BM25: {len(payloads):,} chunks.")

    bm25_ret = SilverBM25Retriever(bm25=bm25, payloads=payloads, top_k=20)
    dense_ret = QdrantLiveDenseRetriever(client=qdrant_client, model=dense_model, top_k=20)

    # Bộ hợp nhất RRF chuẩn của LlamaIndex (QueryFusionRetriever)
    llama_fusion = QueryFusionRetriever(
        retrievers=[bm25_ret, dense_ret],
        similarity_top_k=K,
        num_queries=1,
        mode="reciprocal_rerank",
        use_async=False,
        llm=MockLLM(),
    )

    metrics = {
        "llamaindex_bm25": {"ndcg": [], "recall": [], "lat": []},
        "llamaindex_dense": {"ndcg": [], "recall": [], "lat": []},
        "llamaindex_query_fusion_rrf": {"ndcg": [], "recall": [], "lat": []},
        "custom_routed_adaptive_hybrid": {"ndcg": [], "recall": [], "lat": []},
    }

    print(f">> [3/4] Bắt đầu đối chứng 1-đối-1 trên {len(test_set)} câu Test...\n")
    for idx, item in enumerate(test_set, start=1):
        q = item["question"]
        grd = item["relevant_docs"]

        # 1. LlamaIndex BM25 Retriever
        t0 = time()
        bm_nodes = bm25_ret.retrieve(q)
        dt_bm = (time() - t0) * 1000
        rel_bm = [1 if is_relevant_strict(n.node.metadata, grd) else 0 for n in bm_nodes[:K]]
        metrics["llamaindex_bm25"]["ndcg"].append(calc_ndcg_at_k(rel_bm))
        metrics["llamaindex_bm25"]["recall"].append(calc_recall_at_k(rel_bm))
        metrics["llamaindex_bm25"]["lat"].append(dt_bm)

        # 2. LlamaIndex Qdrant Dense Retriever
        t0 = time()
        dn_nodes = dense_ret.retrieve(q)
        dt_dn = (time() - t0) * 1000
        rel_dn = [1 if is_relevant_strict(n.node.metadata, grd) else 0 for n in dn_nodes[:K]]
        metrics["llamaindex_dense"]["ndcg"].append(calc_ndcg_at_k(rel_dn))
        metrics["llamaindex_dense"]["recall"].append(calc_recall_at_k(rel_dn))
        metrics["llamaindex_dense"]["lat"].append(dt_dn)

        # 3. LlamaIndex QueryFusionRetriever (reciprocal_rerank chuẩn framework)
        t0 = time()
        lf_nodes = llama_fusion.retrieve(q)
        dt_lf = (time() - t0) * 1000
        rel_lf = [1 if is_relevant_strict(n.node.metadata, grd) else 0 for n in lf_nodes[:K]]
        metrics["llamaindex_query_fusion_rrf"]["ndcg"].append(calc_ndcg_at_k(rel_lf))
        metrics["llamaindex_query_fusion_rrf"]["recall"].append(calc_recall_at_k(rel_lf))
        metrics["llamaindex_query_fusion_rrf"]["lat"].append(dt_lf)

        # 4. Hệ thống tự xây của Nhóm 2: Routed Adaptive Hybrid (ACAF + Query Router)
        t0 = time()
        route = classify_query_intent_route(q)
        if route == "LEXICAL":
            chosen = [n.node.metadata for n in bm_nodes[:K]]
            dt_custom = dt_bm + (time() - t0) * 1000
        elif route == "DENSE":
            chosen = [n.node.metadata for n in dn_nodes[:K]]
            dt_custom = dt_dn + (time() - t0) * 1000
        else:
            alpha_q = compute_adaptive_alpha([n.score for n in bm_nodes])
            beta_q = 1.0 - alpha_q
            fused = {}
            for r, n in enumerate(bm_nodes):
                cid = n.node.node_id
                fused.setdefault(cid, {"meta": n.node.metadata, "score": 0.0})
                fused[cid]["score"] += alpha_q / (r + 1 + 20)
            for r, n in enumerate(dn_nodes):
                cid = n.node.node_id
                fused.setdefault(cid, {"meta": n.node.metadata, "score": 0.0})
                fused[cid]["score"] += beta_q / (r + 1 + 60)
            chosen = [v["meta"] for _, v in sorted(fused.items(), key=lambda x: x[1]["score"], reverse=True)[:K]]
            dt_custom = dt_bm + dt_dn + (time() - t0) * 1000

        rel_c = [1 if is_relevant_strict(p, grd) else 0 for p in chosen]
        metrics["custom_routed_adaptive_hybrid"]["ndcg"].append(calc_ndcg_at_k(rel_c))
        metrics["custom_routed_adaptive_hybrid"]["recall"].append(calc_recall_at_k(rel_c))
        metrics["custom_routed_adaptive_hybrid"]["lat"].append(dt_custom)

        if idx % 10 == 0:
            print(
                f"  [{idx:2d}/{len(test_set)}] LlamaIndex RRF nDCG={np.mean(metrics['llamaindex_query_fusion_rrf']['ndcg']):.4f} "
                f"| Custom Routed Hybrid nDCG={np.mean(metrics['custom_routed_adaptive_hybrid']['ndcg']):.4f}"
            )

    print("\n" + "=" * 98)
    print(f"{'Phương pháp / Framework':<42} | {'nDCG@10':<10} | {'Recall@10':<10} | {'Độ trễ TB (ms)'}")
    print("-" * 98)
    summary = {}
    labels = {
        "llamaindex_bm25": "1. LlamaIndex BM25 BaseRetriever",
        "llamaindex_dense": "2. LlamaIndex Qdrant Dense (BGE-M3)",
        "llamaindex_query_fusion_rrf": "3. LlamaIndex QueryFusionRetriever (RRF)",
        "custom_routed_adaptive_hybrid": "4. Tự xây: Routed Adaptive Hybrid (Nhóm 2)",
    }
    for k_name, title in labels.items():
        nd = float(np.mean(metrics[k_name]["ndcg"]))
        rc = float(np.mean(metrics[k_name]["recall"]))
        lt = float(np.mean(metrics[k_name]["lat"]))
        print(f"{title:<42} | {nd:<10.4f} | {rc:<10.4f} | {lt:<10.1f}")
        summary[k_name] = {"ndcg_at_10": round(nd, 4), "recall_at_10": round(rc, 4), "avg_latency_ms": round(lt, 1)}
    print("=" * 98)

    out_payload = {
        "llama_index_core_version": getattr(llama_index.core, "__version__", "unknown"),
        "test_size": len(test_set),
        "seed": 42,
        "qdrant_vectors": info.points_count,
        "parquet_chunks": len(payloads),
        "results": summary,
        "delta_ndcg_custom_vs_llamaindex": round(
            summary["custom_routed_adaptive_hybrid"]["ndcg_at_10"] - summary["llamaindex_query_fusion_rrf"]["ndcg_at_10"], 4
        ),
        "speedup_custom_vs_llamaindex_pct": round(
            (1.0 - summary["custom_routed_adaptive_hybrid"]["avg_latency_ms"] / max(1.0, summary["llamaindex_query_fusion_rrf"]["avg_latency_ms"])) * 100, 1
        ),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, ensure_ascii=False, indent=2)
    print(f"\n[OK] Đã lưu log đối chứng LlamaIndex tại: {OUT_JSON}")


if __name__ == "__main__":
    main()
