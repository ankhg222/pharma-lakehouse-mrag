# ==============================================================================
# DSPY MODULE CHO CHATBOT MULTIMODAL RAG DƯỢC PHẨM (PHƯƠNG ÁN A)
# - Bọc trực tiếp API Gateway FastAPI hiện có (http://localhost:8001)
# - Thay bộ định tuyến Regex cứng bằng DSPy Signature + Optimizer (Train/Dev/Test)
# - Đo lường Faithfulness định lượng (Citation Check + Dosage Number Grounding)
# - Hỗ trợ cả Ollama cục bộ (deepseek-r1:7b) và API thương mại (OpenAI/Gemini)
# ==============================================================================

import os
import re
import sys
import io
import json
import time
import random
import argparse
from typing import Literal, List, Dict, Any, Tuple
from pathlib import Path

import requests
import dspy

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE_DIR = Path(r"e:\TLCN\RAG")
DATA_DIR = BASE_DIR / "data"
EVAL_PATH = DATA_DIR / "eval_dataset.json"
SPLITS_PATH = DATA_DIR / "dspy_splits_200.json"
COMPILED_ROUTER_PATH = DATA_DIR / "dspy_router_compiled.json"
COMPILED_RAG_PATH = DATA_DIR / "dspy_pharma_rag_compiled.json"
EVAL_LOG_PATH = DATA_DIR / "dspy_eval_results.json"

GATEWAY_URL = os.environ.get("MRAG_GATEWAY_URL", "http://localhost:8001")

INTENT_LABELS = [
    "Chỉ định",
    "Liều dùng",
    "Tác dụng phụ",
    "Chống chỉ định",
    "Tương tác thuốc",
]

IntentType = Literal[
    "Chỉ định",
    "Liều dùng",
    "Tác dụng phụ",
    "Chống chỉ định",
    "Tương tác thuốc",
]


# ==============================================================================
# 1. CẤU HÌNH MÔ HÌNH NGÔN NGỮ (DSPy 3.5.0)
# ==============================================================================

def configure_lm(
    model: str = "ollama_chat/deepseek-r1:7b",
    api_base: str = "http://localhost:11434/v1",
    api_key: str = "ollama",
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> dspy.LM:
    """Khởi tạo và cấu hình DSPy LM (tương thích DSPy 3.5.0 + Ollama / OpenAI / Gemini)."""
    kwargs: Dict[str, Any] = {
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if model.startswith("ollama"):
        kwargs["api_base"] = api_base
        kwargs["api_key"] = api_key or "ollama"
    elif api_base:
        kwargs["api_base"] = api_base
        if api_key:
            kwargs["api_key"] = api_key
    elif api_key:
        kwargs["api_key"] = api_key

    lm = dspy.LM(model, **kwargs)
    dspy.configure(lm=lm)
    return lm


# ==============================================================================
# 2. TÁCH TẬP DỮ LIỆU NGHIÊM NGẶT TRAIN / DEV / TEST (STRATIFIED 100 / 50 / 50)
# ==============================================================================

def load_or_create_splits(seed: int = 42) -> Dict[str, List[Dict[str, Any]]]:
    """
    Tách 200 câu hỏi cân bằng (40 câu/nhóm x 5 nhóm) thành:
      - train: 100 câu (20 câu/nhóm)
      - dev  :  50 câu (10 câu/nhóm)
      - test :  50 câu (10 câu/nhóm) - giữ kín hoàn toàn cho nghiệm thu cuối
    """
    with open(EVAL_PATH, "r", encoding="utf-8-sig") as f:
        dataset = json.load(f)

    if SPLITS_PATH.exists():
        with open(SPLITS_PATH, "r", encoding="utf-8") as f:
            saved = json.load(f)
        by_id = {item["id"]: item for item in dataset}
        return {
            split: [by_id[qid] for qid in qids if qid in by_id]
            for split, qids in saved["splits"].items()
        }

    rng = random.Random(seed)
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for item in dataset:
        by_type.setdefault(item["type"], []).append(item)

    train, dev, test = [], [], []
    for label in sorted(by_type.keys()):
        items = list(by_type[label])
        rng.shuffle(items)
        n = len(items)
        n_train = n // 2          # 20
        n_dev = (n - n_train) // 2 # 10
        train.extend(items[:n_train])
        dev.extend(items[n_train : n_train + n_dev])
        test.extend(items[n_train + n_dev :])

    rng.shuffle(train)
    rng.shuffle(dev)
    rng.shuffle(test)

    payload = {
        "seed": seed,
        "total": len(dataset),
        "counts": {"train": len(train), "dev": len(dev), "test": len(test)},
        "splits": {
            "train": [x["id"] for x in train],
            "dev": [x["id"] for x in dev],
            "test": [x["id"] for x in test],
        },
    }
    with open(SPLITS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return {"train": train, "dev": dev, "test": test}


# ==============================================================================
# 3. BỘ ĐỊNH TUYẾN REGEX BASELINE (ĐỂ ĐỐI CHỨNG TRỰC TIẾP VỚI DSPY)
# ==============================================================================

def regex_classify_intent(question: str) -> str:
    """Bộ phân loại ý định dựa trên quy tắc từ khóa/regex hiện tại của hệ thống."""
    ql = question.lower()
    if any(k in ql for k in ["tương tác", "uống chung", "dùng cùng", "kết hợp", "phối hợp", "uống với", "ảnh hưởng"]):
        return "Tương tác thuốc"
    if any(k in ql for k in ["chống chỉ định", "không được dùng", "cấm dùng", "không nên dùng", "ai không nên"]):
        return "Chống chỉ định"
    if any(k in ql for k in ["tác dụng phụ", "phản ứng phụ", "ngộ độc", "độc tính", "dị ứng", "tai biến", "tác hại"]):
        return "Tác dụng phụ"
    if any(k in ql for k in ["liều", "uống bao nhiêu", "hàm lượng", "cách dùng", "uống như thế nào"]):
        return "Liều dùng"
    if any(k in ql for k in ["chỉ định", "điều trị", "chữa bệnh", "công dụng", "dùng để làm gì"]):
        return "Chỉ định"
    return "Chỉ định"


# ==============================================================================
# 4. BỌC API GATEWAY FASTAPI (http://localhost:8001)
# ==============================================================================

def retrieve_from_gateway(
    question: str,
    top_k_text: int = 5,
    top_k_images: int = 1,
    gateway_url: str = GATEWAY_URL,
    timeout: int = 90,
) -> Dict[str, Any]:
    """
    Gọi trực tiếp API Gateway FastAPI của đồ án để lấy ngữ cảnh đa phương thức:
    - /api/v1/retrieve/text       -> lấy danh sách chunk có [chunk_id] rõ ràng
    - /api/v1/retrieve/hybrid-all -> lấy cảnh báo Neo4j + ảnh Bounding Box + đối soát biệt dược
    """
    text_chunks: List[str] = []
    chunk_ids: List[str] = []
    safety_alert = None
    citations: List[str] = []
    images: List[Dict[str, Any]] = []

    try:
        r_text = requests.post(
            f"{gateway_url}/api/v1/retrieve/text",
            json={"query": question, "top_k": top_k_text, "mode": "routed"},
            timeout=timeout,
        )
        if r_text.status_code == 200:
            data_t = r_text.json()
            for idx, item in enumerate(data_t.get("results", []), start=1):
                cid = str(item.get("chunk_id") or f"C{idx}")
                content = str(item.get("content", "")).strip()
                src = item.get("source_name") or item.get("source_title") or "Lakehouse"
                if content:
                    chunk_ids.append(cid)
                    text_chunks.append(f"[{cid}] ({src}): {content[:900]}")
    except Exception as e:
        text_chunks.append(f"[ERR_TEXT] Không gọi được /api/v1/retrieve/text: {e}")

    try:
        r_hyb = requests.post(
            f"{gateway_url}/api/v1/retrieve/hybrid-all",
            json={"query": question, "top_k_text": top_k_text, "top_k_images": top_k_images},
            timeout=timeout,
        )
        if r_hyb.status_code == 200:
            data_h = r_hyb.json()
            safety_alert = data_h.get("safety_alert")
            citations = data_h.get("citations", [])
            images = data_h.get("referenced_images", [])
            if safety_alert:
                chunk_ids.append("NEO4J_ALERT")
                text_chunks.insert(0, f"[NEO4J_ALERT] {safety_alert}")
    except Exception:
        pass

    return {
        "context_list": text_chunks,
        "chunk_ids": chunk_ids,
        "safety_alert": safety_alert,
        "citations": citations,
        "images": images,
    }


# ==============================================================================
# 5. DSPY SIGNATURES & MODULES
# ==============================================================================

def normalize_intent(raw: str) -> str:
    """Chuẩn hóa nhãn đầu ra của LLM về đúng 1 trong 5 nhãn chính (tránh crash khi câu hỏi đa ý định)."""
    s = str(raw or "").strip().lower()
    # Ưu tiên khớp chính xác trước
    for label in INTENT_LABELS:
        if s == label.lower():
            return label
    # Nếu LLM trả về nhiều nhãn (vd: 'Chống chỉ định; Tương tác thuốc'), lấy nhãn xuất hiện đầu tiên theo độ ưu tiên lâm sàng
    for label in ["Tương tác thuốc", "Chống chỉ định", "Tác dụng phụ", "Liều dùng", "Chỉ định"]:
        if label.lower() in s:
            return label
    return regex_classify_intent(s)


class PharmaIntentRoute(dspy.Signature):
    """Phân loại câu hỏi dược lâm sàng tiếng Việt (kể cả thiếu dấu hoặc diễn đạt tự nhiên) vào DUY NHẤT 1 nhãn chính."""
    question: str = dspy.InputField(desc="Câu hỏi của bác sĩ, dược sĩ hoặc người bệnh về thuốc.")
    intent: str = dspy.OutputField(desc="CHỈ trả về DUY NHẤT 1 trong 5 chuỗi sau, không giải thích thêm: Chỉ định, Liều dùng, Tác dụng phụ, Chống chỉ định, Tương tác thuốc.")


class PharmaGroundedAnswer(dspy.Signature):
    """Trả lời câu hỏi dược phẩm bằng tiếng Việt CHỈ dựa trên ngữ cảnh được cung cấp.
    BẮT BUỘC trích dẫn mã nguồn dạng [chunk_id] (ví dụ [NEO4J_ALERT] hoặc mã trong ngoặc vuông đầu mỗi đoạn ngữ cảnh) ngay sau mỗi ý quan trọng.
    Tuyệt đối KHÔNG tự suy đoán con số liều lượng ngoài ngữ cảnh. Nếu thiếu thông tin, nói rõ không đủ dữ liệu."""
    intent: str = dspy.InputField(desc="Nhóm ý định câu hỏi đã phân loại.")
    context: List[str] = dspy.InputField(desc="Danh sách các đoạn ngữ cảnh sạch từ Data Lakehouse và Neo4j kèm mã [chunk_id].")
    question: str = dspy.InputField(desc="Câu hỏi dược lâm sàng cần trả lời.")
    answer: str = dspy.OutputField(desc="Câu trả lời tiếng Việt ngắn gọn, chính xác lâm sàng, BẮT BUỘC có trích dẫn dạng [chunk_id].")


class PharmaRouterModule(dspy.Module):
    def __init__(self, use_cot: bool = False):
        super().__init__()
        self.classify = dspy.ChainOfThought(PharmaIntentRoute) if use_cot else dspy.Predict(PharmaIntentRoute)

    def forward(self, question: str):
        pred = self.classify(question=question)
        return dspy.Prediction(intent=normalize_intent(pred.intent))


class PharmaDSPyRAG(dspy.Module):
    def __init__(self, top_k_text: int = 5, use_cot: bool = False):
        super().__init__()
        self.top_k_text = top_k_text
        self.route = PharmaRouterModule(use_cot=False)
        self.generate = dspy.ChainOfThought(PharmaGroundedAnswer) if use_cot else dspy.Predict(PharmaGroundedAnswer)

    def forward(self, question: str, context: List[str] = None):
        route_pred = self.route(question=question)
        intent = route_pred.intent
        retrieved = None
        if context is None:
            retrieved = retrieve_from_gateway(question, top_k_text=self.top_k_text)
            context = retrieved["context_list"]
        gen_pred = self.generate(intent=intent, context=context, question=question)
        return dspy.Prediction(
            intent=intent,
            answer=gen_pred.answer,
            context=context,
            safety_alert=retrieved["safety_alert"] if retrieved else None,
            citations=retrieved["citations"] if retrieved else [],
            images=retrieved["images"] if retrieved else [],
        )


# ==============================================================================
# 6. METRIC ĐỊNH LƯỢNG Y KHOA (CITATION + DOSAGE NUMBER GROUNDING)
# ==============================================================================

def extract_chunk_ids_from_context(context_list: List[str]) -> set:
    ids = set()
    for c in context_list:
        m = re.match(r"^\s*\[([^\]]+)\]", str(c))
        if m:
            ids.add(m.group(1).strip())
    return ids


def extract_dosage_numbers(text: str) -> set:
    """Trích xuất các con số gắn với đơn vị y khoa (mg, g, ml, giờ, lần, %, tuổi, kg) để tránh nhầm số thứ tự."""
    pattern = r"(\d+(?:[.,]\d+)?)\s*(?:mg|g|ml|mL|mcg|µg|ui|iu|giờ|lần|ngày|%|tuổi|kg|viên)"
    return {m.replace(",", ".") for m in re.findall(pattern, text, flags=re.IGNORECASE)}


def router_accuracy_metric(example, pred, trace=None) -> float:
    return float(str(pred.intent).strip().lower() == str(example.intent).strip().lower())


def pharma_faithfulness_metric(example, pred, trace=None) -> float:
    """
    Metric định lượng độ trung thực (Faithfulness) tất định cho y dược:
      1. Citation Grounding (50%): Có trích dẫn [chunk_id] và 100% mã trích dẫn đều tồn tại trong ngữ cảnh.
      2. Dosage Number Grounding (50%): Mọi con số liều lượng (kèm đơn vị y khoa) trong câu trả lời
         đều xuất hiện trong ngữ cảnh truy xuất (chống ảo giác liều lượng).
    """
    answer = str(getattr(pred, "answer", "") or "")
    context_list = getattr(pred, "context", None) or getattr(example, "context", []) or []

    ctx_ids = extract_chunk_ids_from_context(context_list)
    cited_ids = set(re.findall(r"\[([^\]]+)\]", answer))
    # Lọc các bracket hợp lệ (bỏ qua markdown link kiểu ![alt])
    valid_cited = {c.strip() for c in cited_ids if c.strip() in ctx_ids}
    hallucinated_cited = {c.strip() for c in cited_ids if c.strip() not in ctx_ids and not c.strip().startswith("Ảnh")}

    cite_ok = 1.0 if (len(valid_cited) > 0 and len(hallucinated_cited) == 0) else (
        0.5 if len(valid_cited) > 0 else 0.0
    )

    ctx_text = " ".join(str(c) for c in context_list)
    ans_nums = extract_dosage_numbers(answer)
    ctx_nums = extract_dosage_numbers(ctx_text)
    if not ans_nums:
        num_ok = 1.0  # Câu trả lời không chứa số liều lượng -> không vi phạm số liệu
    else:
        matched = sum(1 for n in ans_nums if n in ctx_nums)
        num_ok = matched / len(ans_nums)

    return round(0.5 * cite_ok + 0.5 * num_ok, 4)


# ==============================================================================
# 7. CHẠY THỰC NGHIỆM & DEMO CLI
# ==============================================================================

def run_router_eval(args):
    splits = load_or_create_splits(seed=42)
    train_raw = splits["train"]
    test_raw = splits["test"][: args.limit] if args.limit else splits["test"]

    print(f"=== ĐÁNH GIÁ BỘ ĐỊNH TUYẾN Ý ĐỊNH (TEST SET: {len(test_raw)} câu độc lập) ===")

    # 1. Regex Baseline
    t0 = time.time()
    regex_correct = sum(1 for x in test_raw if regex_classify_intent(x["question"]) == x["type"])
    regex_acc = regex_correct / len(test_raw)
    regex_ms = (time.time() - t0) * 1000 / len(test_raw)
    print(f"[1] Regex Baseline     : Accuracy = {regex_acc:.4f} ({regex_correct}/{len(test_raw)}) | Latency = {regex_ms:.2f} ms/câu")

    # 2. DSPy Baseline (Zero-shot)
    configure_lm(model=args.model, api_base=args.api_base, api_key=args.api_key, max_tokens=2048)
    test_ex = [dspy.Example(question=x["question"], intent=x["type"]).with_inputs("question") for x in test_raw]
    train_ex = [dspy.Example(question=x["question"], intent=x["type"]).with_inputs("question") for x in train_raw]

    router = PharmaRouterModule(use_cot=args.cot)
    t0 = time.time()
    base_hits = 0
    for ex in test_ex:
        pred = router(question=ex.question)
        base_hits += int(router_accuracy_metric(ex, pred))
    base_acc = base_hits / len(test_ex)
    base_ms = (time.time() - t0) * 1000 / len(test_ex)
    print(f"[2] DSPy Zero-shot     : Accuracy = {base_acc:.4f} ({base_hits}/{len(test_ex)}) | Latency = {base_ms:.1f} ms/câu")

    # 3. DSPy Compiled (LabeledFewShot k=5 - 1 ví dụ/nhóm từ train set)
    fewshot_demos = []
    seen = set()
    for ex in train_ex:
        if ex.intent not in seen:
            fewshot_demos.append(ex)
            seen.add(ex.intent)
        if len(seen) == 5:
            break

    optimizer = dspy.LabeledFewShot(k=5)
    compiled_router = optimizer.compile(PharmaRouterModule(use_cot=args.cot), trainset=fewshot_demos)
    compiled_router.save(str(COMPILED_ROUTER_PATH))

    t0 = time.time()
    comp_hits = 0
    for ex in test_ex:
        pred = compiled_router(question=ex.question)
        comp_hits += int(router_accuracy_metric(ex, pred))
    comp_acc = comp_hits / len(test_ex)
    comp_ms = (time.time() - t0) * 1000 / len(test_ex)
    print(f"[3] DSPy Few-Shot (k=5): Accuracy = {comp_acc:.4f} ({comp_hits}/{len(test_ex)}) | Latency = {comp_ms:.1f} ms/câu")
    print(f"Đã lưu module tối ưu tại: {COMPILED_ROUTER_PATH}")

    result = {
        "mode": "router-eval",
        "model": args.model,
        "dspy_version": dspy.__version__,
        "test_size": len(test_raw),
        "regex_baseline": {"accuracy": regex_acc, "correct": regex_correct, "latency_ms": round(regex_ms, 2)},
        "dspy_zeroshot": {"accuracy": base_acc, "correct": base_hits, "latency_ms": round(base_ms, 1)},
        "dspy_fewshot_k5": {"accuracy": comp_acc, "correct": comp_hits, "latency_ms": round(comp_ms, 1)},
    }
    with open(EVAL_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


def run_rag_eval(args):
    splits = load_or_create_splits(seed=42)
    test_raw = splits["test"][: args.limit] if args.limit else splits["test"][:10]

    print(f"=== ĐÁNH GIÁ END-TO-END DSPY + API GATEWAY ({len(test_raw)} câu Test độc lập) ===")
    configure_lm(model=args.model, api_base=args.api_base, api_key=args.api_key, max_tokens=2048)

    rag = PharmaDSPyRAG(top_k_text=5, use_cot=args.cot)
    scores = []
    router_hits = 0
    latencies = []
    records = []

    for i, item in enumerate(test_raw, start=1):
        t0 = time.time()
        pred = rag(question=item["question"])
        dt = (time.time() - t0) * 1000
        ex = dspy.Example(question=item["question"], intent=item["type"], context=pred.context)
        f_score = pharma_faithfulness_metric(ex, pred)
        r_ok = int(router_accuracy_metric(ex, pred))
        scores.append(f_score)
        router_hits += r_ok
        latencies.append(dt)
        print(f"[{i}/{len(test_raw)}] {item['id']} | Intent: {pred.intent} (gold={item['type']}) | Faithfulness={f_score:.2f} | {dt:.0f} ms")
        records.append({
            "id": item["id"],
            "question": item["question"],
            "gold_intent": item["type"],
            "pred_intent": pred.intent,
            "faithfulness": f_score,
            "latency_ms": round(dt, 1),
            "answer_preview": str(pred.answer)[:300],
            "num_images": len(pred.images or []),
        })

    avg_faith = sum(scores) / len(scores)
    avg_route = router_hits / len(test_raw)
    avg_lat = sum(latencies) / len(latencies)
    print("\n--- TỔNG KẾT RAG END-TO-END (DSPy + Gateway) ---")
    print(f"  Router Accuracy : {avg_route:.4f} ({router_hits}/{len(test_raw)})")
    print(f"  Faithfulness    : {avg_faith:.4f}")
    print(f"  Avg Latency     : {avg_lat:.1f} ms")

    rag.save(str(COMPILED_RAG_PATH))
    out = {
        "mode": "rag-eval",
        "model": args.model,
        "dspy_version": dspy.__version__,
        "test_size": len(test_raw),
        "router_accuracy": round(avg_route, 4),
        "avg_faithfulness": round(avg_faith, 4),
        "avg_latency_ms": round(avg_lat, 1),
        "records": records,
    }
    with open(EVAL_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Đã lưu log kết quả tại: {EVAL_LOG_PATH}")


def run_demo(args):
    configure_lm(model=args.model, api_base=args.api_base, api_key=args.api_key, max_tokens=2048)
    rag = PharmaDSPyRAG(top_k_text=5, use_cot=args.cot)
    t0 = time.time()
    pred = rag(question=args.query)
    dt = (time.time() - t0) * 1000
    f_score = pharma_faithfulness_metric(dspy.Example(question=args.query, context=pred.context), pred)

    print("=" * 80)
    print(f"CÂU HỎI      : {args.query}")
    print(f"Ý ĐỊNH (DSPy): {pred.intent}")
    print(f"FAITHFULNESS : {f_score:.4f} | ĐỘ TRỄ: {dt:.0f} ms")
    print("=" * 80)
    print(pred.answer)
    if pred.images:
        print("\n--- ẢNH MINH CHỨNG DƯỢC THƯ ---")
        for img in pred.images:
            print(f"  - Trang {img.get('page_number')}: {img.get('image_url')}")


def main():
    parser = argparse.ArgumentParser(description="DSPy Module cho Chatbot Multimodal RAG Dược phẩm")
    parser.add_argument("--mode", choices=["split", "router-eval", "rag-eval", "demo"], default="demo")
    parser.add_argument("--model", default="ollama_chat/deepseek-r1:7b", help="Tên model DSPy (vd: ollama_chat/deepseek-r1:7b, openai/gpt-4o-mini)")
    parser.add_argument("--api-base", default="http://localhost:11434/v1")
    parser.add_argument("--api-key", default="ollama")
    parser.add_argument("--limit", type=int, default=5, help="Số câu test (để chạy nhanh trên máy cục bộ)")
    parser.add_argument("--cot", action="store_true", help="Bật ChainOfThought thay vì Predict")
    parser.add_argument("--query", default="Paracetamol có chống chỉ định và tương tác thuốc gì nguy hiểm?")
    args = parser.parse_args()

    if args.mode == "split":
        splits = load_or_create_splits(seed=42)
        print("Đã tạo bộ tách Train/Dev/Test:", {k: len(v) for k, v in splits.items()})
    elif args.mode == "router-eval":
        run_router_eval(args)
    elif args.mode == "rag-eval":
        run_rag_eval(args)
    else:
        run_demo(args)


if __name__ == "__main__":
    main()
