# ==============================================================================
# ĐÁNH GIÁ CHÉO QUY MÔ 200 CÂU: LLAMAINDEX FAITHFULNESSEVALUATOR & RELEVANCYEVALUATOR
# - Tối ưu tốc độ: ép giám khảo Ollama xuất tối đa 10 token (num_predict=10)
#   cho câu trả lời YES/NO, giảm thời gian chạy ~5-6x trên GPU 4GB
# - Lưu checkpoint sau mỗi 10 câu vào data/llamaindex_evaluators_200.json
# - Báo cáo tách bạch: Held-out Test 50 câu & Toàn tập 200 câu
# ==============================================================================

import os
import re
import sys
import io
import json
import time
import warnings
from pathlib import Path
from typing import List, Dict, Any

import requests
import dspy
from llama_index.llms.ollama import Ollama
from llama_index.core.evaluation import FaithfulnessEvaluator, RelevancyEvaluator
from llama_index.core.prompts import PromptTemplate

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.dspy_module.dspy_pharma_rag import (
    DATA_DIR,
    EVAL_PATH,
    GATEWAY_URL,
    INTENT_LABELS,
    configure_lm,
    load_or_create_splits,
    PharmaGroundedAnswer,
    extract_chunk_ids_from_context,
    extract_dosage_numbers,
)

warnings.filterwarnings("ignore")

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

OUT_JSON = DATA_DIR / "llamaindex_evaluators_200.json"


def retrieve_fast(question: str, top_k_text: int = 2) -> List[str]:
    chunks: List[str] = []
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
                    chunks.append(f"[{cid}] ({src}): {content[:400]}")
    except Exception:
        pass

    try:
        r_g = requests.post(f"{GATEWAY_URL}/api/v1/retrieve/graph", json={"query": question}, timeout=30)
        if r_g.status_code == 200:
            gdata = r_g.json()
            if gdata.get("warning_flag") and gdata.get("facts_found"):
                parts = [
                    f"CẢNH BÁO ({f.get('severity','HIGH')}): {f.get('subject')} -> {f.get('relation')} -> {f.get('object')}. {f.get('clinical_evidence')}"
                    for f in gdata["facts_found"]
                ]
                chunks.insert(0, f"[NEO4J_ALERT] {' | '.join(parts)[:350]}")
    except Exception:
        pass
    return chunks


def summarize(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not records:
        return {}
    n = len(records)
    dspy_f = sum(r["dspy_faithfulness"] for r in records) / n
    dspy_d = sum(r["dspy_dosage_ok"] for r in records) / n
    li_f = sum(1 for r in records if r["llamaindex_faithfulness_pass"])
    li_r = sum(1 for r in records if r["llamaindex_relevancy_pass"])
    per_class = {}
    for lbl in INTENT_LABELS:
        sub = [r for r in records if r["type"] == lbl]
        if sub:
            per_class[lbl] = {
                "n": len(sub),
                "dspy_faithfulness": round(sum(r["dspy_faithfulness"] for r in sub) / len(sub), 4),
                "llamaindex_faithfulness": round(sum(1 for r in sub if r["llamaindex_faithfulness_pass"]) / len(sub), 4),
                "llamaindex_relevancy": round(sum(1 for r in sub if r["llamaindex_relevancy_pass"]) / len(sub), 4),
            }
    return {
        "n": n,
        "dspy_deterministic_faithfulness": round(dspy_f, 4),
        "dspy_dosage_grounding": round(dspy_d, 4),
        "llamaindex_faithfulness_pass_rate": round(li_f / n, 4),
        "llamaindex_faithfulness_passed": li_f,
        "llamaindex_relevancy_pass_rate": round(li_r / n, 4),
        "llamaindex_relevancy_passed": li_r,
        "per_class": per_class,
    }


def main():
    print("=" * 98)
    print("ĐÁNH GIÁ CHÉO QUY MÔ 200 CÂU: LLAMAINDEX FAITHFULNESSEVALUATOR & RELEVANCYEVALUATOR")
    print("=" * 98)

    splits = load_or_create_splits(seed=42)
    # Chạy 50 câu Test độc lập TRƯỚC, sau đó chạy tiếp 50 Dev + 100 Train = đủ 200 câu
    ordered_items = (
        [(x, "test") for x in splits["test"]]
        + [(x, "dev") for x in splits["dev"]]
        + [(x, "train") for x in splits["train"]]
    )
    print(f">> Tổng quy mô: {len(ordered_items)} câu (50 Test đầu tiên -> 50 Dev -> 100 Train).")

    # Hỗ trợ resume từ checkpoint nếu đã có
    records: List[Dict[str, Any]] = []
    done_ids = set()
    if OUT_JSON.exists():
        try:
            prev = json.load(open(OUT_JSON, "r", encoding="utf-8"))
            records = prev.get("records", [])
            done_ids = {r["id"] for r in records}
            print(f">> Resume từ checkpoint: đã xong {len(done_ids)}/200 câu.")
        except Exception:
            pass

    configure_lm(model="ollama_chat/qwen2.5:3b", api_base="http://localhost:11434/v1", api_key="ollama", max_tokens=180)
    gen = dspy.Predict(PharmaGroundedAnswer)

    judge_llm = Ollama(
        model="qwen2.5:3b",
        base_url="http://localhost:11434",
        request_timeout=120.0,
        temperature=0.0,
        additional_kwargs={"num_predict": 10},
    )
    vn_faith_prompt = PromptTemplate(
        "Kiểm tra xem CÂU TRẢ LỜI có được hỗ trợ bởi NGỮ CẢNH không.\n"
        "CHỈ trả lời ĐÚNG 1 TỪ: YES hoặc NO.\n\n"
        "NGỮ CẢNH:\n{context_str}\n\n"
        "CÂU TRẢ LỜI:\n{query_str}\n\n"
        "Kết luận (YES hoặc NO):"
    )
    vn_rel_prompt = PromptTemplate(
        "Kiểm tra xem CÂU TRẢ LỜI và NGỮ CẢNH có đúng trọng tâm CÂU HỎI không.\n"
        "CHỈ trả lời ĐÚNG 1 TỪ: YES hoặc NO.\n\n"
        "CÂU HỎI & CÂU TRẢ LỜI:\n{query_str}\n\n"
        "NGỮ CẢNH:\n{context_str}\n\n"
        "Kết luận (YES hoặc NO):"
    )
    faith_eval = FaithfulnessEvaluator(llm=judge_llm, eval_template=vn_faith_prompt)
    rel_eval = RelevancyEvaluator(llm=judge_llm, eval_template=vn_rel_prompt)

    t_start = time.time()
    for idx, (item, split_name) in enumerate(ordered_items, start=1):
        if item["id"] in done_ids:
            continue
        q = item["question"]
        lbl = item["type"]
        t0 = time.time()

        ctx_list = retrieve_fast(q, top_k_text=2)
        pred = gen(intent=lbl, context=ctx_list, question=q)
        ans = str(getattr(pred, "answer", "") or "")

        ctx_ids = extract_chunk_ids_from_context(ctx_list)
        cited_ids = set(re.findall(r"\[([^\]]+)\]", ans))
        valid_cited = {c.strip() for c in cited_ids if c.strip() in ctx_ids}
        hallucinated = {c.strip() for c in cited_ids if c.strip() not in ctx_ids and not c.strip().startswith("Ảnh")}
        cite_ok = 1.0 if (len(valid_cited) > 0 and len(hallucinated) == 0) else (0.5 if len(valid_cited) > 0 else 0.0)

        ans_nums = extract_dosage_numbers(ans)
        ctx_nums = extract_dosage_numbers(" ".join(ctx_list))
        num_ok = 1.0 if not ans_nums else sum(1 for n in ans_nums if n in ctx_nums) / len(ans_nums)
        dspy_f = round(0.5 * cite_ok + 0.5 * num_ok, 4)

        f_res = faith_eval.evaluate(response=ans, contexts=ctx_list)
        r_res = rel_eval.evaluate(query=q, response=ans, contexts=ctx_list)
        dt = (time.time() - t0) * 1000

        records.append({
            "id": item["id"],
            "split": split_name,
            "type": lbl,
            "dspy_faithfulness": dspy_f,
            "dspy_dosage_ok": round(num_ok, 4),
            "llamaindex_faithfulness_pass": bool(f_res.passing),
            "llamaindex_relevancy_pass": bool(r_res.passing),
            "latency_ms": round(dt, 1),
        })
        done_ids.add(item["id"])

        if len(records) % 10 == 0 or len(records) == len(ordered_items):
            s_all = summarize(records)
            s_test = summarize([r for r in records if r["split"] == "test"])
            payload = {
                "model": "qwen2.5:3b (Ollama local, num_predict=10 judge)",
                "seed": 42,
                "completed": len(records),
                "total": len(ordered_items),
                "test_50_summary": s_test,
                "full_summary": s_all,
                "records": records,
            }
            with open(OUT_JSON, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            print(
                f"  [{len(records):3d}/200] DSPy Faith={s_all['dspy_deterministic_faithfulness']:.4f} "
                f"| LI Faith={s_all['llamaindex_faithfulness_pass_rate']:.4f} ({s_all['llamaindex_faithfulness_passed']}/{len(records)}) "
                f"| LI Rel={s_all['llamaindex_relevancy_pass_rate']:.4f} ({s_all['llamaindex_relevancy_passed']}/{len(records)}) "
                f"| Elapsed={time.time()-t_start:.1f}s"
            )

    print("\n" + "=" * 98)
    s_test = summarize([r for r in records if r["split"] == "test"])
    s_all = summarize(records)
    print(f"TỔNG KẾT TEST 50 CÂU  : DSPy={s_test['dspy_deterministic_faithfulness']:.4f} | LI Faith={s_test['llamaindex_faithfulness_pass_rate']:.4f} ({s_test['llamaindex_faithfulness_passed']}/50) | LI Rel={s_test['llamaindex_relevancy_pass_rate']:.4f} ({s_test['llamaindex_relevancy_passed']}/50)")
    print(f"TỔNG KẾT TOÀN TẬP 200 : DSPy={s_all['dspy_deterministic_faithfulness']:.4f} | LI Faith={s_all['llamaindex_faithfulness_pass_rate']:.4f} ({s_all['llamaindex_faithfulness_passed']}/200) | LI Rel={s_all['llamaindex_relevancy_pass_rate']:.4f} ({s_all['llamaindex_relevancy_passed']}/200)")
    print("=" * 98)
    print(f"[OK] Đã lưu kết quả 200 câu tại: {OUT_JSON}")


if __name__ == "__main__":
    main()
