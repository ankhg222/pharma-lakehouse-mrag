# ==============================================================================
# ĐÁNH GIÁ QUY MÔ ĐẦY ĐỦ DSPY 3.5.0 CHO CHATBOT MULTIMODAL RAG DƯỢC PHẨM
# 1. Bộ định tuyến (Router):
#    - Tập Test độc lập (50 câu, 10 câu/nhóm)
#    - Toàn tập 200 câu (200 câu, 40 câu/nhóm)
#    - Tập Stress Test Nhiễu / Không dấu tiếng Việt (50 câu Test bỏ dấu)
#    So sánh: Regex Baseline vs DSPy Zero-shot vs DSPy Few-Shot (k=5)
# 2. End-to-End RAG & Faithfulness trên TOÀN BỘ 50 câu Test độc lập:
#    So sánh: DSPy Zero-shot (Baseline) vs DSPy Few-Shot Compiled (k=2 từ Train)
#    Phân rã chi tiết theo 5 nhóm ý định lâm sàng + lưu toàn bộ log JSON.
# ==============================================================================

import os
import re
import sys
import io
import json
import time
import unicodedata
from pathlib import Path
from typing import List, Dict, Any

import requests
import dspy

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unified_loader import load_text_graph_eval
from src.dspy_module.dspy_pharma_rag import (
    BASE_DIR,
    DATA_DIR,
    EVAL_PATH,
    GATEWAY_URL,
    INTENT_LABELS,
    configure_lm,
    regex_classify_intent,
    normalize_intent,
    PharmaRouterModule,
    PharmaGroundedAnswer,
    extract_chunk_ids_from_context,
    extract_dosage_numbers,
    router_accuracy_metric,
    pharma_faithfulness_metric,
)

def load_or_create_splits():
    return (
        load_text_graph_eval(split="train"),
        load_text_graph_eval(split="dev"),
        load_text_graph_eval(split="test"),
    )

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

OUT_ROUTER_JSON = Path(__file__).resolve().parent / "out_dspy_full_router_200.json"
OUT_RAG_JSON = Path(__file__).resolve().parent / "out_dspy_full_rag_test50.json"
COMPILED_RAG_FS_PATH = DATA_DIR / "dspy_rag_fewshot_compiled.json"


def strip_vietnamese_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt để tạo tập Stress Test truy vấn thực tế (người dùng gõ không dấu)."""
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def retrieve_fast_from_gateway(question: str, top_k_text: int = 3) -> Dict[str, Any]:
    """Gọi song song nhẹ /retrieve/text + /retrieve/graph (tránh gọi trùng text như /hybrid-all)."""
    chunks: List[str] = []
    chunk_ids: List[str] = []
    safety_alert = None

    try:
        r_t = requests.post(
            f"{GATEWAY_URL}/api/v1/retrieve/text",
            json={"query": question, "top_k": top_k_text, "mode": "routed"},
            timeout=60,
        )
        if r_t.status_code == 200:
            for idx, item in enumerate(r_t.json().get("results", []), start=1):
                cid = str(item.get("chunk_id") or f"C{idx}")
                content = str(item.get("content", "")).strip()
                src = item.get("source_name") or item.get("source_title") or "Lakehouse"
                if content:
                    chunk_ids.append(cid)
                    chunks.append(f"[{cid}] ({src}): {content[:550]}")
    except Exception as e:
        chunks.append(f"[ERR_TEXT] {e}")

    try:
        r_g = requests.post(
            f"{GATEWAY_URL}/api/v1/retrieve/graph",
            json={"query": question},
            timeout=30,
        )
        if r_g.status_code == 200:
            gdata = r_g.json()
            if gdata.get("warning_flag") and gdata.get("facts_found"):
                parts = [
                    f"CẢNH BÁO ({f.get('severity','HIGH')}): {f.get('subject')} -> {f.get('relation')} -> {f.get('object')}. {f.get('clinical_evidence')}"
                    for f in gdata["facts_found"]
                ]
                safety_alert = " | ".join(parts)
                chunk_ids.insert(0, "NEO4J_ALERT")
                chunks.insert(0, f"[NEO4J_ALERT] {safety_alert[:450]}")
    except Exception:
        pass

    return {"context_list": chunks, "chunk_ids": chunk_ids, "safety_alert": safety_alert}


class FastGroundedGenerator(dspy.Module):
    def __init__(self):
        super().__init__()
        self.generate = dspy.Predict(PharmaGroundedAnswer)

    def forward(self, intent: str, context: List[str], question: str):
        return self.generate(intent=intent, context=context, question=question)


def run_router_200():
    print("=" * 95)
    print("PHẦN 1: ĐÁNH GIÁ BỘ ĐỊNH TUYẾN Ý ĐỊNH (TEST 50 + TOÀN TẬP 200 + STRESS TEST 50 KHÔNG DẤU)")
    print("=" * 95)

    configure_lm(model="ollama_chat/qwen2.5:3b", api_base="http://localhost:11434/v1", api_key="ollama", max_tokens=64)
    splits = load_or_create_splits(seed=42)
    train_raw = splits["train"]
    test_raw = splits["test"]
    with open(EVAL_PATH, "r", encoding="utf-8-sig") as f:
        all_200 = json.load(f)

    # Tạo 5 ví dụ mẫu cân bằng từ tập Train (1 ví dụ/nhóm)
    train_ex = [dspy.Example(question=x["question"], intent=x["type"]).with_inputs("question") for x in train_raw]
    fewshot_demos = []
    seen = set()
    for ex in train_ex:
        if ex.intent not in seen:
            fewshot_demos.append(ex)
            seen.add(ex.intent)
        if len(seen) == 5:
            break

    router_zs = PharmaRouterModule(use_cot=False)
    router_fs = dspy.LabeledFewShot(k=5).compile(PharmaRouterModule(use_cot=False), trainset=fewshot_demos)

    def eval_split(items, name, transform=None):
        t0 = time.time()
        rx_ok = 0
        for x in items:
            q = transform(x["question"]) if transform else x["question"]
            if regex_classify_intent(q) == x["type"]:
                rx_ok += 1
        rx_ms = (time.time() - t0) * 1000 / len(items)

        t0 = time.time()
        zs_ok = 0
        for idx, x in enumerate(items, 1):
            q = transform(x["question"]) if transform else x["question"]
            pred = router_zs(question=q)
            if pred.intent == x["type"]:
                zs_ok += 1
        zs_ms = (time.time() - t0) * 1000 / len(items)

        t0 = time.time()
        fs_ok = 0
        per_class = {lbl: {"total": 0, "regex": 0, "zs": 0, "fs": 0} for lbl in INTENT_LABELS}
        for x in items:
            q = transform(x["question"]) if transform else x["question"]
            lbl = x["type"]
            per_class[lbl]["total"] += 1
            if regex_classify_intent(q) == lbl:
                per_class[lbl]["regex"] += 1
            pred = router_fs(question=q)
            if pred.intent == lbl:
                fs_ok += 1
                per_class[lbl]["fs"] += 1
        fs_ms = (time.time() - t0) * 1000 / len(items)

        print(f"\n[{name} - N={len(items)}]")
        print(f"  Regex Baseline      : {rx_ok}/{len(items)} = {rx_ok/len(items):.4f} ({rx_ms:.2f} ms/câu)")
        print(f"  DSPy Zero-shot      : {zs_ok}/{len(items)} = {zs_ok/len(items):.4f} ({zs_ms:.1f} ms/câu)")
        print(f"  DSPy Few-Shot (k=5) : {fs_ok}/{len(items)} = {fs_ok/len(items):.4f} ({fs_ms:.1f} ms/câu)")
        return {
            "n": len(items),
            "regex": {"correct": rx_ok, "accuracy": round(rx_ok / len(items), 4), "latency_ms": round(rx_ms, 2)},
            "dspy_zeroshot": {"correct": zs_ok, "accuracy": round(zs_ok / len(items), 4), "latency_ms": round(zs_ms, 1)},
            "dspy_fewshot_k5": {"correct": fs_ok, "accuracy": round(fs_ok / len(items), 4), "latency_ms": round(fs_ms, 1)},
            "per_class_fs": {k: {"total": v["total"], "regex": v["regex"], "fs": v["fs"]} for k, v in per_class.items()},
        }

    res_test50 = eval_split(test_raw, "1. Held-out Test Set (Chuẩn tiếng Việt có dấu)")
    res_noisy50 = eval_split(test_raw, "2. Stress Test Nhiễu (50 câu Test bỏ dấu tiếng Việt)", transform=strip_vietnamese_accents)

    # Full 200 (Regex vs DSPy Few-Shot k=5)
    t0 = time.time()
    rx200 = sum(1 for x in all_200 if regex_classify_intent(x["question"]) == x["type"])
    rx200_ms = (time.time() - t0) * 1000 / len(all_200)

    t0 = time.time()
    fs200 = 0
    for idx, x in enumerate(all_200, 1):
        pred = router_fs(question=x["question"])
        if pred.intent == x["type"]:
            fs200 += 1
        if idx % 50 == 0:
            print(f"  ... Full 200 Router progress: {idx}/200 (Few-Shot correct={fs200})")
    fs200_ms = (time.time() - t0) * 1000 / len(all_200)
    print(f"\n[3. Toàn tập 200 câu (N=200)]")
    print(f"  Regex Baseline      : {rx200}/200 = {rx200/200:.4f} ({rx200_ms:.2f} ms/câu)")
    print(f"  DSPy Few-Shot (k=5) : {fs200}/200 = {fs200/200:.4f} ({fs200_ms:.1f} ms/câu)")

    router_summary = {
        "model": "ollama_chat/qwen2.5:3b",
        "dspy_version": dspy.__version__,
        "seed": 42,
        "test_50_clean": res_test50,
        "test_50_unaccented_stress": res_noisy50,
        "full_200_clean": {
            "n": 200,
            "regex": {"correct": rx200, "accuracy": round(rx200 / 200, 4), "latency_ms": round(rx200_ms, 2)},
            "dspy_fewshot_k5": {"correct": fs200, "accuracy": round(fs200 / 200, 4), "latency_ms": round(fs200_ms, 1)},
        },
    }
    with open(OUT_ROUTER_JSON, "w", encoding="utf-8") as f:
        json.dump(router_summary, f, ensure_ascii=False, indent=2)
    print(f"\n[OK] Đã lưu kết quả Router 200 câu tại: {OUT_ROUTER_JSON}")
    return router_summary


def run_rag_test50():
    print("\n" + "=" * 95)
    print("PHẦN 2: ĐÁNH GIÁ END-TO-END RAG & FAITHFULNESS TRÊN TOÀN BỘ 50 CÂU TEST ĐỘC LẬP")
    print("So sánh: [Baseline Zero-shot] vs [DSPy Few-Shot Compiled (k=2 từ tập Train)]")
    print("=" * 95)

    configure_lm(model="ollama_chat/qwen2.5:3b", api_base="http://localhost:11434/v1", api_key="ollama", max_tokens=384)
    splits = load_or_create_splits(seed=42)
    train_raw = splits["train"]
    test_raw = splits["test"]

    # 1. Truy xuất trước ngữ cảnh từ API Gateway cho toàn bộ 50 câu Test (đảm bảo công bằng 100% cùng ngữ cảnh)
    print(">> [1/3] Đang truy xuất ngữ cảnh từ API Gateway (Qdrant + Neo4j) cho 50 câu Test...")
    t_ret = time.time()
    cached_test = []
    for idx, item in enumerate(test_raw, 1):
        ret = retrieve_fast_from_gateway(item["question"], top_k_text=3)
        cached_test.append({**item, "context": ret["context_list"], "safety_alert": ret["safety_alert"]})
        if idx % 10 == 0:
            print(f"   Đã truy xuất {idx}/50 câu ({time.time() - t_ret:.1f}s)")

    # 2. Tạo 2 ví dụ mẫu chuẩn (có trích dẫn [chunk_id] rõ ràng) từ tập Train cho DSPy LabeledFewShot
    print(">> [2/3] Đang biên dịch module DSPy Few-Shot (k=2) từ tập Train...")
    demo_items = [train_raw[0], train_raw[1]]
    rag_demos = []
    for dm in demo_items:
        ret_dm = retrieve_fast_from_gateway(dm["question"], top_k_text=2)
        cids = ret_dm["chunk_ids"]
        first_cid = cids[0] if cids else "C1"
        snippet = ret_dm["context_list"][0][:220] if ret_dm["context_list"] else ""
        # Mẫu câu trả lời ngắn gọn, bám sát ngữ cảnh, có mã [chunk_id] rõ ràng
        gold_ans = f"Dựa trên tài liệu y khoa truy xuất được, thông tin về {dm['drug_entity']} ({dm['type']}): {snippet} [{first_cid}]."
        rag_demos.append(
            dspy.Example(
                intent=dm["type"],
                context=ret_dm["context_list"],
                question=dm["question"],
                answer=gold_ans,
            ).with_inputs("intent", "context", "question")
        )

    gen_zs = FastGroundedGenerator()
    gen_fs = dspy.LabeledFewShot(k=2).compile(FastGroundedGenerator(), trainset=rag_demos)
    gen_fs.save(str(COMPILED_RAG_FS_PATH))

    def eval_generator(gen_mod, label_name):
        scores, cite_hits, num_hits, lats = [], [], [], []
        per_class = {lbl: [] for lbl in INTENT_LABELS}
        records = []
        for idx, item in enumerate(cached_test, 1):
            t0 = time.time()
            pred = gen_mod(intent=item["type"], context=item["context"], question=item["question"])
            dt = (time.time() - t0) * 1000

            ans = str(getattr(pred, "answer", "") or "")
            ctx = item["context"]
            ctx_ids = extract_chunk_ids_from_context(ctx)
            cited_ids = set(re.findall(r"\[([^\]]+)\]", ans))
            valid_cited = {c.strip() for c in cited_ids if c.strip() in ctx_ids}
            hallucinated_cited = {c.strip() for c in cited_ids if c.strip() not in ctx_ids and not c.strip().startswith("Ảnh")}
            cite_ok = 1.0 if (len(valid_cited) > 0 and len(hallucinated_cited) == 0) else (0.5 if len(valid_cited) > 0 else 0.0)

            ans_nums = extract_dosage_numbers(ans)
            ctx_nums = extract_dosage_numbers(" ".join(ctx))
            num_ok = 1.0 if not ans_nums else sum(1 for n in ans_nums if n in ctx_nums) / len(ans_nums)
            f_score = round(0.5 * cite_ok + 0.5 * num_ok, 4)

            scores.append(f_score)
            cite_hits.append(cite_ok)
            num_hits.append(num_ok)
            lats.append(dt)
            per_class[item["type"]].append(f_score)
            records.append({
                "id": item["id"],
                "type": item["type"],
                "faithfulness": f_score,
                "cite_ok": cite_ok,
                "num_ok": round(num_ok, 4),
                "latency_ms": round(dt, 1),
            })
            if idx % 10 == 0:
                print(f"   [{label_name}] {idx}/50 | Avg Faith={sum(scores)/len(scores):.4f} | Cite={sum(cite_hits)/len(cite_hits):.4f} | Num={sum(num_hits)/len(num_hits):.4f}")

        summary = {
            "n": len(cached_test),
            "avg_faithfulness": round(sum(scores) / len(scores), 4),
            "avg_citation_grounding": round(sum(cite_hits) / len(cite_hits), 4),
            "avg_dosage_grounding": round(sum(num_hits) / len(num_hits), 4),
            "perfect_count": sum(1 for s in scores if s >= 0.999),
            "avg_latency_ms": round(sum(lats) / len(lats), 1),
            "per_class_faithfulness": {k: round(sum(v) / len(v), 4) for k, v in per_class.items() if v},
            "records": records,
        }
        print(f"\n>>> KẾT QUẢ [{label_name}] (N=50 Test):")
        print(f"    Faithfulness TB     : {summary['avg_faithfulness']:.4f} (Đạt 1.00: {summary['perfect_count']}/50)")
        print(f"    Citation Grounding  : {summary['avg_citation_grounding']:.4f}")
        print(f"    Dosage Grounding    : {summary['avg_dosage_grounding']:.4f}")
        print(f"    Độ trễ TB (LLM)     : {summary['avg_latency_ms']:.1f} ms")
        return summary

    print(">> [3/3] Bắt đầu đo Baseline Zero-shot vs DSPy Few-Shot (k=2) trên 50 câu Test...")
    zs_summary = eval_generator(gen_zs, "DSPy Zero-shot Baseline")
    fs_summary = eval_generator(gen_fs, "DSPy Few-Shot Compiled (k=2)")

    out = {
        "model": "ollama_chat/qwen2.5:3b",
        "dspy_version": dspy.__version__,
        "seed": 42,
        "test_size": len(cached_test),
        "baseline_zeroshot": zs_summary,
        "dspy_fewshot_k2": fs_summary,
        "delta_faithfulness": round(fs_summary["avg_faithfulness"] - zs_summary["avg_faithfulness"], 4),
    }
    with open(OUT_RAG_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n[OK] Đã lưu kết quả RAG 50 câu Test tại: {OUT_RAG_JSON}")
    return out


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["router", "rag", "all"], default="all")
    args = p.parse_args()
    if args.part in ("router", "all"):
        run_router_200()
    if args.part in ("rag", "all"):
        run_rag_test50()
