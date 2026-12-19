# -*- coding: utf-8 -*-
"""
Nâng cấp tầng Silver Lakehouse bằng LlamaParse v2 (agentic) trên TOÀN BỘ 55 bảng biểu khó
(label == 'Table') của Dược thư Quốc gia Việt Nam 2022.
- Tái sử dụng kết quả 6 bảng đã chạy ở pilot (tiết kiệm credit).
- Chạy song song 4 luồng (ThreadPoolExecutor) + lưu checkpoint sau mỗi 10 bảng.
- Xuất phân vùng Parquet chuẩn 10 cột Silver Lakehouse:
  E:\TLCN\RAG\data\silver\llamaparse_tables\duoc_thu_llamaparse_55_tables.parquet
- Xuất log đánh giá Trước (OCR cũ) vs Sau (LlamaParse v2):
  E:\TLCN\RAG\data\llamaparse_55_tables_results.json
"""
import io
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from llama_cloud import LlamaCloud

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE_DIR = Path(r"E:\TLCN\RAG")
SURYA_DIR = BASE_DIR / "surya_layout"
CROPS_META = SURYA_DIR / "layout_crops_metadata.jsonl"
OCR_PATH = BASE_DIR / "data" / "ocr_results.json"
PILOT_JSON = BASE_DIR / "data" / "llamaparse_pilot_results.json"
OUT_JSON = BASE_DIR / "data" / "llamaparse_55_tables_results.json"
OUT_PARQUET = BASE_DIR / "data" / "silver" / "llamaparse_tables" / "duoc_thu_llamaparse_55_tables.parquet"
ENV_PATH = BASE_DIR / ".env"

DOSAGE_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:mg|g|mcg|µg|ml|mL|IU|UI|giờ|ngày|tuần|kg|m2|lần|%)\b",
    flags=re.IGNORECASE,
)


def load_api_key() -> str:
    key = os.environ.get("LLAMA_CLOUD_API_KEY", "").strip()
    if key:
        return key
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("LLAMA_CLOUD_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("Missing LLAMA_CLOUD_API_KEY in environment or .env")


def count_md_table_rows(text: str) -> int:
    rows = 0
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("|") and s.endswith("|") and s.count("|") >= 3:
            if not re.fullmatch(r"[\|\s:\-]+", s):
                rows += 1
    return rows


def count_html_table_rows(text: str) -> int:
    return len(re.findall(r"<tr\b", text, flags=re.IGNORECASE))


def analyze_text(text: str) -> dict:
    table_rows = max(count_md_table_rows(text), count_html_table_rows(text))
    dosages = DOSAGE_RE.findall(text)
    return {
        "char_count": len(text.strip()),
        "has_structured_table": table_rows >= 2,
        "table_rows": table_rows,
        "dosage_tokens": len(dosages),
    }


def parse_one(api_key: str, crop: dict, ocr_txt: str) -> dict:
    img_path = SURYA_DIR / crop["crop_path"]
    client = LlamaCloud(api_key=api_key)
    old_m = analyze_text(ocr_txt)
    t0 = time.time()
    err = None
    lp_md = ""
    try:
        res = client.parsing.parse(
            upload_file=img_path,
            tier="agentic",
            version="latest",
            expand=["markdown"],
        )
        pages = getattr(getattr(res, "markdown", None), "pages", None) or []
        lp_md = "\n\n".join(getattr(p, "markdown", "") or "" for p in pages).strip()
    except Exception as e:
        err = str(e)
    dt = time.time() - t0
    new_m = analyze_text(lp_md)
    return {
        "crop_id": crop["crop_id"],
        "source_page": crop["source_page"],
        "crop_filename": crop["crop_filename"],
        "crop_path": crop["crop_path"],
        "crop_dimensions": crop.get("crop_dimensions", []),
        "latency_sec": round(dt, 2),
        "error": err,
        "old_ocr_metrics": old_m,
        "llamaparse_metrics": new_m,
        "llamaparse_markdown": lp_md,
    }


def main():
    api_key = load_api_key()
    crops = [
        json.loads(l)
        for l in CROPS_META.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    tables = [c for c in crops if c.get("label") == "Table" and (SURYA_DIR / c["crop_path"]).exists()]
    ocr_data = json.loads(OCR_PATH.read_text(encoding="utf-8"))

    # Load existing cached results (from previous run or pilot)
    cached = {}
    if OUT_JSON.exists():
        prev = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        for r in prev.get("samples", []):
            if r.get("llamaparse_markdown") and not r.get("error"):
                cached[r["crop_id"]] = r
    if PILOT_JSON.exists():
        pil = json.loads(PILOT_JSON.read_text(encoding="utf-8"))
        for r in pil.get("samples", []):
            cid = r["crop_id"]
            if cid not in cached and r.get("llamaparse_markdown") and len(r["llamaparse_markdown"]) < 2490:
                cached[cid] = {
                    "crop_id": cid,
                    "source_page": r["source_page"],
                    "crop_filename": r["crop_filename"],
                    "crop_path": f"crops\\{r['crop_filename']}",
                    "crop_dimensions": r.get("crop_dimensions", []),
                    "latency_sec": r.get("latency_sec", 0.0),
                    "error": None,
                    "old_ocr_metrics": analyze_text(ocr_data.get(r["source_page"], "")),
                    "llamaparse_metrics": analyze_text(r["llamaparse_markdown"]),
                    "llamaparse_markdown": r["llamaparse_markdown"],
                }

    todo = [c for c in tables if c["crop_id"] not in cached]
    print("=" * 92)
    print(f"NÂNG CẤP SILVER LAKEHOUSE: LLAMAPARSE V2 (AGENTIC) TRÊN {len(tables)} BẢNG DƯỢC THƯ")
    print(f"  • Đã có sẵn trong cache : {len(cached)} bảng")
    print(f"  • Cần chạy mới          : {len(todo)} bảng (4 luồng song song)")
    print("=" * 92)

    t_start = time.time()
    done_cnt = 0
    if todo:
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(parse_one, api_key, c, ocr_data.get(c["source_page"], "")): c for c in todo}
            for fut in as_completed(futs):
                res = fut.result()
                done_cnt += 1
                cached[res["crop_id"]] = res
                st = "OK" if not res["error"] else f"ERR: {res['error'][:50]}"
                print(
                    f"  [{done_cnt:02d}/{len(todo):02d}] {res['crop_filename'][:55]:55s} | "
                    f"tbl={res['llamaparse_metrics']['has_structured_table']} "
                    f"rows={res['llamaparse_metrics']['table_rows']:2d} "
                    f"dos={res['llamaparse_metrics']['dosage_tokens']:2d} | {res['latency_sec']:.1f}s | {st}"
                )
                if done_cnt % 10 == 0:
                    OUT_JSON.write_text(
                        json.dumps({"samples": list(cached.values())}, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )

    # Order results identically to metadata
    ordered = [cached[c["crop_id"]] for c in tables if c["crop_id"] in cached]
    ok_rows = [r for r in ordered if not r.get("error") and r.get("llamaparse_markdown")]
    n = len(ordered)
    n_ok = len(ok_rows)

    summary = {
        "total_tables": n,
        "parsed_success": n_ok,
        "failed": n - n_ok,
        "old_ocr_structured_table_count": sum(1 for r in ok_rows if r["old_ocr_metrics"]["has_structured_table"]),
        "old_ocr_structured_table_rate": round(sum(1 for r in ok_rows if r["old_ocr_metrics"]["has_structured_table"]) / max(n_ok, 1), 4),
        "llamaparse_structured_table_count": sum(1 for r in ok_rows if r["llamaparse_metrics"]["has_structured_table"]),
        "llamaparse_structured_table_rate": round(sum(1 for r in ok_rows if r["llamaparse_metrics"]["has_structured_table"]) / max(n_ok, 1), 4),
        "old_ocr_total_table_rows": sum(r["old_ocr_metrics"]["table_rows"] for r in ok_rows),
        "llamaparse_total_table_rows": sum(r["llamaparse_metrics"]["table_rows"] for r in ok_rows),
        "llamaparse_total_dosage_tokens": sum(r["llamaparse_metrics"]["dosage_tokens"] for r in ok_rows),
        "avg_latency_sec": round(sum(r["latency_sec"] for r in ok_rows) / max(n_ok, 1), 2),
        "total_wall_sec": round(time.time() - t_start, 1),
    }

    OUT_JSON.write_text(
        json.dumps({"summary": summary, "samples": ordered}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Export clean Silver Parquet partition (exact 10-column schema)
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    now_iso = datetime.now(timezone.utc).isoformat()
    pq_rows = []
    for r in ok_rows:
        pq_rows.append({
            "chunk_id": f"LLAMAPARSE_{r['crop_id']}",
            "content": r["llamaparse_markdown"],
            "context_path": f"Dược thư Quốc gia Việt Nam 2022 > {r['source_page']} > Bảng biểu (LlamaParse v2)",
            "source_url": f"minio://gold-zone/crops/{r['crop_filename']}",
            "source_title": r["source_page"],
            "trust_score": np.float32(1.0),
            "domain": "national_formulary",
            "source_name": "duoc_thu_llamaparse",
            "modality": "table_markdown",
            "ingestion_ts": now_iso,
        })
    df = pd.DataFrame(pq_rows)
    df["trust_score"] = df["trust_score"].astype("float32")
    df.to_parquet(OUT_PARQUET, index=False, compression="snappy")

    print("\n" + "=" * 92)
    print("HOÀN TẤT NÂNG CẤP SILVER LAKEHOUSE BẰNG LLAMAPARSE V2:")
    print(f"  • Thành công                 : {n_ok}/{n} bảng")
    print(f"  • Giữ cấu trúc bảng Markdown : OCR cũ = {summary['old_ocr_structured_table_count']}/{n_ok} ({summary['old_ocr_structured_table_rate']*100:.1f}%)  →  LlamaParse = {summary['llamaparse_structured_table_count']}/{n_ok} ({summary['llamaparse_structured_table_rate']*100:.1f}%)")
    print(f"  • Tổng số dòng bảng sạch     : OCR cũ = {summary['old_ocr_total_table_rows']}  →  LlamaParse = {summary['llamaparse_total_table_rows']} dòng")
    print(f"  • Tổng biểu thức liều/đơn vị : {summary['llamaparse_total_dosage_tokens']} biểu thức")
    print(f"  • Thời gian TB / bảng        : {summary['avg_latency_sec']} s (tổng wall time: {summary['total_wall_sec']} s)")
    print(f"  • Đã xuất Silver Parquet     : {OUT_PARQUET} ({OUT_PARQUET.stat().st_size/1024:.1f} KB)")
    print(f"  • Đã lưu log đầy đủ          : {OUT_JSON}")
    print("=" * 92)


if __name__ == "__main__":
    main()
