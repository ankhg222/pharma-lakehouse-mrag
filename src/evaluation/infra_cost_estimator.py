"""
Infrastructure Sizing, Cost Estimator & TCO Analyzer
He thong Data Lakehouse + Multimodal RAG phuc vu truy van thong tin duoc pham.

Chuc nang:
1. Do truc tiep tai nguyen RAM/CPU cua cac container Docker (Qdrant, Neo4j, MinIO, Dify)
   va dung luong o dia thuc te cua kho du lieu Lakehouse tren may.
2. Dinh luong hieu qua tiet kiem RAM/Disk nho kien truc Data Lakehouse (so voi Non-Lakehouse).
3. De xuat cau hinh ha tang trien khai thuc te (doc lap voi may phat trien) va tinh TCO
   cho 3 quy mo su dung x 3 mo hinh trien khai (On-Premise Local, Hybrid, Full Cloud).
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import io
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
DEFAULT_OUT_JSON = DATA_DIR / "infra_cost_analysis.json"

# ==============================================================================
# 1. THONG SO GOC DA DO TU HE THONG THUC TE (BAO CAO CHUONG 5)
# ==============================================================================
MEASURED_BASELINE = {
    "bronze_json_count": 16316,
    "bronze_json_mb": 6504.69,
    "silver_parquet_files": 41,
    "silver_parquet_mb": 85.84,
    "silver_chunks": 202910,
    "non_lakehouse_chunks": 398865,
    "qdrant_points_total": 250573,
    "qdrant_vector_dim": 1024,
    "neo4j_nodes_layer1": 225705,
    "neo4j_drugs": 46,
    "neo4j_diseases": 20,
    "neo4j_bridge_edges": 1335,
    "vpp_macro_crops": 3609,
    "surya_detail_crops": 6730,
    "llamaparse_tables_upgraded": 55,
    "llamaparse_credits_used": 550,
    "avg_input_tokens_per_query": 2000,
    "avg_output_tokens_per_query": 450,
    "unaccented_dspy_fallback_ratio": 0.15,
    "dspy_router_input_tokens": 350,
    "dspy_router_output_tokens": 40,
}

# Bang gia tham chieu cong khai (USD) - co the truyen lai qua tham so CLI
PRICING_DEFAULTS = {
    "usd_to_vnd": 25500.0,
    "electricity_vnd_per_kwh": 3000.0,
    "capex_amortization_months": 36,
    # Cloud LLM API (Gemini 2.5 Flash-Lite / GPT-4o-mini muc tham chieu)
    "cloud_llm_input_usd_per_1m": 0.10,
    "cloud_llm_output_usd_per_1m": 0.40,
    # Cloud Storage S3 & EBS SSD
    "s3_usd_per_gb_month": 0.023,
    "ssd_usd_per_gb_month": 0.10,
}


@dataclass
class DeploymentScenario:
    tier_id: str
    tier_name: str
    queries_per_day: int
    concurrent_users: int
    data_scale_factor: float
    # On-Premise 100% Local recommendation (independent of dev laptop)
    onprem_spec: str
    onprem_llm_model: str
    onprem_capex_vnd: float
    onprem_power_watts: float
    onprem_hours_per_day: float
    onprem_maint_vnd_month: float
    # Hybrid recommendation (On-Prem / Light VPS DB + Cloud LLM API)
    hybrid_spec: str
    hybrid_capex_vnd: float
    hybrid_infra_usd_month: float
    hybrid_power_watts: float
    # Full Cloud Managed recommendation
    cloud_spec: str
    cloud_compute_usd_month: float
    cloud_qdrant_usd_month: float
    cloud_neo4j_usd_month: float
    cloud_storage_gb: float
    cloud_network_usd_month: float


DEFAULT_SCENARIOS: List[DeploymentScenario] = [
    DeploymentScenario(
        tier_id="tier1_clinic",
        tier_name="Cap 1: Phong kham / Nha thuoc nho",
        queries_per_day=500,
        concurrent_users=5,
        data_scale_factor=1.0,
        onprem_spec="Workstation 8C/16T, 32 GB RAM DDR5, 1 TB NVMe, GPU RTX 3060 12 GB",
        onprem_llm_model="Ollama qwen2.5:7b (Q4_K_M, ~2-3s/cau tren GPU 12 GB)",
        onprem_capex_vnd=26_000_000,
        onprem_power_watts=180,
        onprem_hours_per_day=12,
        onprem_maint_vnd_month=300_000,
        hybrid_spec="Mini-Server 6C/12T, 32 GB RAM, 512 GB NVMe (khong GPU) + Cloud LLM API",
        hybrid_capex_vnd=15_500_000,
        hybrid_infra_usd_month=0.0,
        hybrid_power_watts=65,
        cloud_spec="VPS/VM 8 vCPU, 32 GB RAM + Qdrant Cloud 2 GB + Neo4j Aura Pro + S3",
        cloud_compute_usd_month=75.0,
        cloud_qdrant_usd_month=35.0,
        cloud_neo4j_usd_month=65.0,
        cloud_storage_gb=50.0,
        cloud_network_usd_month=10.0,
    ),
    DeploymentScenario(
        tier_id="tier2_district_hospital",
        tier_name="Cap 2: Benh vien tuyen quan / Chuoi nha thuoc vua",
        queries_per_day=5000,
        concurrent_users=30,
        data_scale_factor=2.5,
        onprem_spec="Rack Server 16C/32T, 64 GB RAM ECC, 2 TB NVMe RAID-1, GPU RTX 4090 24 GB",
        onprem_llm_model="vLLM / Ollama qwen2.5:14b (AWQ/Q4, phuc vu dong thoi ~30 bac si)",
        onprem_capex_vnd=92_000_000,
        onprem_power_watts=420,
        onprem_hours_per_day=16,
        onprem_maint_vnd_month=1_000_000,
        hybrid_spec="Server 12C/24T, 64 GB RAM ECC, 1 TB NVMe (khong GPU) + Cloud LLM API",
        hybrid_capex_vnd=42_000_000,
        hybrid_infra_usd_month=0.0,
        hybrid_power_watts=140,
        cloud_spec="Cloud VM 16 vCPU, 64 GB RAM + Qdrant Cloud 8 GB + Neo4j Aura 8 GB + S3",
        cloud_compute_usd_month=185.0,
        cloud_qdrant_usd_month=110.0,
        cloud_neo4j_usd_month=160.0,
        cloud_storage_gb=150.0,
        cloud_network_usd_month=30.0,
    ),
    DeploymentScenario(
        tier_id="tier3_general_hospital",
        tier_name="Cap 3: He thong Benh vien da khoa / Chuoi lon",
        queries_per_day=20000,
        concurrent_users=100,
        data_scale_factor=5.0,
        onprem_spec="Dual-CPU Server 32C/64T, 128 GB RAM ECC, 4 TB NVMe RAID-10, 2x GPU L40S 48 GB",
        onprem_llm_model="vLLM qwen2.5:32b / 72b (Tensor Parallel, HA + Redis Semantic Cache)",
        onprem_capex_vnd=360_000_000,
        onprem_power_watts=950,
        onprem_hours_per_day=24,
        onprem_maint_vnd_month=3_000_000,
        hybrid_spec="Cum 2 Server 16C/32T, 64 GB RAM ECC (HA, khong GPU) + Cloud LLM API",
        hybrid_capex_vnd=110_000_000,
        hybrid_infra_usd_month=0.0,
        hybrid_power_watts=300,
        cloud_spec="Managed K8s (2x 16 vCPU/64 GB) + Qdrant Cloud HA + Neo4j Aura HA + S3",
        cloud_compute_usd_month=420.0,
        cloud_qdrant_usd_month=260.0,
        cloud_neo4j_usd_month=340.0,
        cloud_storage_gb=400.0,
        cloud_network_usd_month=80.0,
    ),
]


# ==============================================================================
# 2. DO TAI NGUYEN THUC TE (DOCKER STATS + O DIA)
# ==============================================================================
def parse_mem_to_mb(mem_str: str) -> float:
    """Chuyen doi chuoi RAM cua docker stats (vd: '161.9MiB', '1.25GiB') sang MB."""
    s = mem_str.strip()
    m = re.match(r"^([\d.]+)\s*([KMGTP]?i?B)$", s, re.IGNORECASE)
    if not m:
        return 0.0
    val = float(m.group(1))
    unit = m.group(2).upper()
    if unit in ("B",):
        return val / (1024 * 1024)
    if unit in ("KB", "KIB"):
        return val / 1024.0
    if unit in ("MB", "MIB"):
        return val
    if unit in ("GB", "GIB"):
        return val * 1024.0
    if unit in ("TB", "TIB"):
        return val * 1024.0 * 1024.0
    return val


def measure_live_docker_stats() -> Dict[str, Any]:
    """Goi 'docker stats --no-stream' de do RAM/CPU thuc te cua cac container dang chay."""
    try:
        out = subprocess.check_output(
            ["docker", "stats", "--no-stream", "--format", "{{.Name}}|{{.CPUPerc}}|{{.MemUsage}}"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=15,
        )
    except Exception as exc:
        return {"docker_running": False, "reason": str(exc), "containers": [], "total_ram_mb": 0.0}

    containers = []
    total_ram_mb = 0.0
    rag_core_ram_mb = 0.0
    dify_stack_ram_mb = 0.0

    for line in out.strip().splitlines():
        parts = line.split("|")
        if len(parts) != 3:
            continue
        name, cpu_str, mem_usage = parts[0].strip(), parts[1].strip(), parts[2].strip()
        used_str = mem_usage.split("/")[0].strip()
        mem_mb = round(parse_mem_to_mb(used_str), 1)
        total_ram_mb += mem_mb
        if name.startswith("mrag-"):
            rag_core_ram_mb += mem_mb
        elif name.startswith("docker-"):
            dify_stack_ram_mb += mem_mb
        containers.append({"name": name, "cpu": cpu_str, "ram_mb": mem_mb})

    containers.sort(key=lambda x: x["ram_mb"], reverse=True)
    return {
        "docker_running": len(containers) > 0,
        "container_count": len(containers),
        "total_ram_mb": round(total_ram_mb, 1),
        "rag_core_ram_mb": round(rag_core_ram_mb, 1),
        "dify_stack_ram_mb": round(dify_stack_ram_mb, 1),
        "containers": containers,
    }


def dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            try:
                total += os.path.getsize(fp)
            except OSError:
                pass
    return round(total / (1024 * 1024), 1)


def measure_local_disk_footprint() -> Dict[str, float]:
    targets = {
        "docker_volumes_qdrant_mb": BASE_DIR / "docker_volumes" / "qdrant_data",
        "docker_volumes_neo4j_mb": BASE_DIR / "docker_volumes" / "neo4j_data",
        "docker_volumes_minio_mb": BASE_DIR / "docker_volumes" / "minio_data",
        "silver_text_parquet_mb": DATA_DIR / "silver" / "text",
        "silver_llamaparse_55_mb": DATA_DIR / "silver" / "llamaparse_tables",
        "gold_inverted_index_mb": DATA_DIR / "gold",
        "bge_m3_model_mb": BASE_DIR / "bge-m3-med-vi",
        "image_pipeline_mb": BASE_DIR / "image_pipeline",
        "surya_layout_mb": BASE_DIR / "surya_layout",
    }
    res = {k: dir_size_mb(p) for k, p in targets.items()}
    res["total_runtime_disk_gb"] = round(sum(res.values()) / 1024.0, 2)
    return res


# ==============================================================================
# 3. DINH CO TAI NGUYEN & HIEU QUA TIET KIEM CUA DATA LAKEHOUSE
# ==============================================================================
def compute_lakehouse_savings() -> Dict[str, Any]:
    dim = MEASURED_BASELINE["qdrant_vector_dim"]
    hnsw_overhead = 1.5  # He so chuan Qdrant: raw float32 * 1.5 cho do thi HNSW

    n_lakehouse = MEASURED_BASELINE["silver_chunks"]
    n_non_lakehouse = MEASURED_BASELINE["non_lakehouse_chunks"]

    ram_lh_fp32_gb = (n_lakehouse * dim * 4 * hnsw_overhead) / (1024 ** 3)
    ram_non_lh_fp32_gb = (n_non_lakehouse * dim * 4 * hnsw_overhead) / (1024 ** 3)
    ram_lh_int8_gb = (n_lakehouse * dim * 1 * hnsw_overhead) / (1024 ** 3)

    disk_bronze_mb = MEASURED_BASELINE["bronze_json_mb"]
    disk_silver_mb = MEASURED_BASELINE["silver_parquet_mb"]

    return {
        "qdrant_ram_lakehouse_fp32_gb": round(ram_lh_fp32_gb, 2),
        "qdrant_ram_non_lakehouse_fp32_gb": round(ram_non_lh_fp32_gb, 2),
        "qdrant_ram_lakehouse_int8_gb": round(ram_lh_int8_gb, 2),
        "qdrant_ram_reduction_pct": round((1.0 - ram_lh_fp32_gb / ram_non_lh_fp32_gb) * 100.0, 1),
        "text_disk_bronze_mb": disk_bronze_mb,
        "text_disk_silver_mb": disk_silver_mb,
        "text_compression_ratio": round(disk_bronze_mb / disk_silver_mb, 2),
        "text_disk_reduction_pct": round((1.0 - disk_silver_mb / disk_bronze_mb) * 100.0, 2),
    }


# ==============================================================================
# 4. TINH TOAN CHI PHI TRIỂN KHAI (CapEx, OpEx, TCO 1N/3N, Break-even)
# ==============================================================================
def compute_monthly_llm_api_usd(queries_per_month: int, pricing: Dict[str, float]) -> float:
    in_tok = MEASURED_BASELINE["avg_input_tokens_per_query"]
    out_tok = MEASURED_BASELINE["avg_output_tokens_per_query"]
    dspy_ratio = MEASURED_BASELINE["unaccented_dspy_fallback_ratio"]
    dspy_in = MEASURED_BASELINE["dspy_router_input_tokens"]
    dspy_out = MEASURED_BASELINE["dspy_router_output_tokens"]

    total_in_tokens = queries_per_month * (in_tok + dspy_ratio * dspy_in)
    total_out_tokens = queries_per_month * (out_tok + dspy_ratio * dspy_out)

    cost_in = (total_in_tokens / 1_000_000.0) * pricing["cloud_llm_input_usd_per_1m"]
    cost_out = (total_out_tokens / 1_000_000.0) * pricing["cloud_llm_output_usd_per_1m"]
    return round(cost_in + cost_out, 2)


def evaluate_scenario(sc: DeploymentScenario, pricing: Dict[str, float]) -> Dict[str, Any]:
    usd_vnd = pricing["usd_to_vnd"]
    elec_vnd = pricing["electricity_vnd_per_kwh"]
    amort_months = pricing["capex_amortization_months"]

    q_month = sc.queries_per_day * 30
    llm_api_usd_month = compute_monthly_llm_api_usd(q_month, pricing)
    llm_api_vnd_month = llm_api_usd_month * usd_vnd

    # --- A. On-Premise 100% Local ---
    onprem_kwh_month = (sc.onprem_power_watts / 1000.0) * sc.onprem_hours_per_day * 30.0
    onprem_elec_vnd_month = onprem_kwh_month * elec_vnd
    onprem_opex_vnd_month = onprem_elec_vnd_month + sc.onprem_maint_vnd_month
    onprem_amort_vnd_month = (sc.onprem_capex_vnd / amort_months) + onprem_opex_vnd_month
    onprem_tco_1y_vnd = sc.onprem_capex_vnd + onprem_opex_vnd_month * 12
    onprem_tco_3y_vnd = sc.onprem_capex_vnd + onprem_opex_vnd_month * 36
    onprem_cost_per_1k_vnd = (onprem_amort_vnd_month / q_month) * 1000.0

    # --- B. Hybrid (On-Prem Light Server khong GPU + Cloud LLM API) ---
    hybrid_kwh_month = (sc.hybrid_power_watts / 1000.0) * sc.onprem_hours_per_day * 30.0
    hybrid_elec_vnd_month = hybrid_kwh_month * elec_vnd
    hybrid_opex_vnd_month = (
        hybrid_elec_vnd_month
        + (sc.hybrid_infra_usd_month * usd_vnd)
        + llm_api_vnd_month
        + (sc.onprem_maint_vnd_month * 0.5)
    )
    hybrid_amort_vnd_month = (sc.hybrid_capex_vnd / amort_months) + hybrid_opex_vnd_month
    hybrid_tco_1y_vnd = sc.hybrid_capex_vnd + hybrid_opex_vnd_month * 12
    hybrid_tco_3y_vnd = sc.hybrid_capex_vnd + hybrid_opex_vnd_month * 36
    hybrid_cost_per_1k_vnd = (hybrid_amort_vnd_month / q_month) * 1000.0

    # --- C. Full Cloud Managed ---
    cloud_storage_usd = sc.cloud_storage_gb * pricing["ssd_usd_per_gb_month"]
    cloud_opex_usd_month = (
        sc.cloud_compute_usd_month
        + sc.cloud_qdrant_usd_month
        + sc.cloud_neo4j_usd_month
        + cloud_storage_usd
        + sc.cloud_network_usd_month
        + llm_api_usd_month
    )
    cloud_opex_vnd_month = cloud_opex_usd_month * usd_vnd
    cloud_tco_1y_vnd = cloud_opex_vnd_month * 12
    cloud_tco_3y_vnd = cloud_opex_vnd_month * 36
    cloud_cost_per_1k_vnd = (cloud_opex_vnd_month / q_month) * 1000.0

    # Diem hoa von (Break-even Month) cua On-Premise so voi Full Cloud
    monthly_saving_vs_cloud = cloud_opex_vnd_month - onprem_opex_vnd_month
    breakeven_vs_cloud_months = (
        round(sc.onprem_capex_vnd / monthly_saving_vs_cloud, 1)
        if monthly_saving_vs_cloud > 0
        else None
    )

    return {
        "tier_id": sc.tier_id,
        "tier_name": sc.tier_name,
        "queries_per_day": sc.queries_per_day,
        "queries_per_month": q_month,
        "concurrent_users": sc.concurrent_users,
        "llm_api_usd_month": llm_api_usd_month,
        "on_premise_local": {
            "recommended_hardware": sc.onprem_spec,
            "recommended_llm": sc.onprem_llm_model,
            "capex_vnd": round(sc.onprem_capex_vnd),
            "opex_vnd_month": round(onprem_opex_vnd_month),
            "amortized_vnd_month": round(onprem_amort_vnd_month),
            "tco_1y_vnd": round(onprem_tco_1y_vnd),
            "tco_3y_vnd": round(onprem_tco_3y_vnd),
            "cost_per_1000_queries_vnd": round(onprem_cost_per_1k_vnd),
            "breakeven_vs_cloud_months": breakeven_vs_cloud_months,
        },
        "hybrid_onprem_cloud_llm": {
            "recommended_hardware": sc.hybrid_spec,
            "capex_vnd": round(sc.hybrid_capex_vnd),
            "opex_vnd_month": round(hybrid_opex_vnd_month),
            "amortized_vnd_month": round(hybrid_amort_vnd_month),
            "tco_1y_vnd": round(hybrid_tco_1y_vnd),
            "tco_3y_vnd": round(hybrid_tco_3y_vnd),
            "cost_per_1000_queries_vnd": round(hybrid_cost_per_1k_vnd),
        },
        "full_cloud_managed": {
            "recommended_architecture": sc.cloud_spec,
            "capex_vnd": 0,
            "opex_usd_month": round(cloud_opex_usd_month, 2),
            "opex_vnd_month": round(cloud_opex_vnd_month),
            "tco_1y_vnd": round(cloud_tco_1y_vnd),
            "tco_3y_vnd": round(cloud_tco_3y_vnd),
            "cost_per_1000_queries_vnd": round(cloud_cost_per_1k_vnd),
        },
    }


def fmt_vnd_m(val: float) -> str:
    return f"{val / 1_000_000.0:,.2f} tr"


def print_report(docker_stats: Dict[str, Any], disk_stats: Dict[str, float], savings: Dict[str, Any], results: List[Dict[str, Any]]):
    print("=" * 102)
    print("PHAN TICH DINH CO TAI NGUYEN & CHI PHI HA TANG TRIEN KHAI (DATA LAKEHOUSE + MULTIMODAL RAG)")
    print("=" * 102)

    print("\n[1] DAU CHAN TAI NGUYEN DO THUC TE TREN HE THONG (PROTOTYPE BASELINE)")
    if docker_stats.get("docker_running"):
        print(
            f"  - Docker dang chay: {docker_stats['container_count']} containers | "
            f"Tong RAM Docker: {docker_stats['total_ram_mb']:,.1f} MB "
            f"(RAG Core: {docker_stats['rag_core_ram_mb']:,.1f} MB | Dify Stack: {docker_stats['dify_stack_ram_mb']:,.1f} MB)"
        )
        for c in docker_stats["containers"][:8]:
            print(f"      * {c['name']:<26s} | RAM: {c['ram_mb']:7.1f} MB | CPU: {c['cpu']}")
    else:
        print("  - Docker hien dang tat (su dung thong so goc da do trong bao cao Chuong 5).")

    print(
        f"  - Dung luong o dia runtime thuc te: {disk_stats['total_runtime_disk_gb']:.2f} GB "
        f"(Qdrant: {disk_stats['docker_volumes_qdrant_mb']:,.1f} MB | "
        f"Neo4j: {disk_stats['docker_volumes_neo4j_mb']:,.1f} MB | "
        f"MinIO: {disk_stats['docker_volumes_minio_mb']:,.1f} MB | "
        f"BGE-M3: {disk_stats['bge_m3_model_mb']:,.1f} MB | "
        f"Anh VPP+Surya: {disk_stats['image_pipeline_mb'] + disk_stats['surya_layout_mb']:,.1f} MB)"
    )

    print("\n[2] HIEU QUA TIET KIEM HA TANG NHO DATA LAKEHOUSE (CHUONG 5)")
    print(
        f"  - Luu tru van ban : Bronze JSON {savings['text_disk_bronze_mb']:,.2f} MB -> "
        f"Silver Parquet {savings['text_disk_silver_mb']:,.2f} MB "
        f"(Nen {savings['text_compression_ratio']}x, giam {savings['text_disk_reduction_pct']}% dung luong)"
    )
    print(
        f"  - RAM Vector Qdrant (HNSW FP32): Non-Lakehouse {savings['qdrant_ram_non_lakehouse_fp32_gb']:.2f} GB -> "
        f"Co Lakehouse {savings['qdrant_ram_lakehouse_fp32_gb']:.2f} GB "
        f"(Giam {savings['qdrant_ram_reduction_pct']}% RAM; con {savings['qdrant_ram_lakehouse_int8_gb']:.2f} GB neu bat int8)"
    )

    print("\n[3] DE XUAT HA TANG & SO SANH TCO THEO 3 CAP TRIEN KHAI THUC TE")
    for r in results:
        op = r["on_premise_local"]
        hy = r["hybrid_onprem_cloud_llm"]
        cl = r["full_cloud_managed"]
        print("\n" + "-" * 102)
        print(
            f"{r['tier_name']} | {r['queries_per_day']:,} cau/ngay ({r['queries_per_month']:,} cau/thang) "
            f"| {r['concurrent_users']} nguoi dong thoi | Phi LLM API uoc tinh: ${r['llm_api_usd_month']:.2f}/thang"
        )
        print("-" * 102)
        print(f"  {'Mo hinh trien khai':<26s} | {'CapEx':>10s} | {'OpEx/thang':>11s} | {'TCO 1 nam':>11s} | {'TCO 3 nam':>11s} | {'VND/1k cau':>10s}")
        print(f"  {'A. On-Premise 100% Local':<26s} | {fmt_vnd_m(op['capex_vnd']):>10s} | {fmt_vnd_m(op['opex_vnd_month']):>11s} | {fmt_vnd_m(op['tco_1y_vnd']):>11s} | {fmt_vnd_m(op['tco_3y_vnd']):>11s} | {op['cost_per_1000_queries_vnd']:>10,d}")
        print(f"  {'B. Hybrid (DB Local+API)':<26s} | {fmt_vnd_m(hy['capex_vnd']):>10s} | {fmt_vnd_m(hy['opex_vnd_month']):>11s} | {fmt_vnd_m(hy['tco_1y_vnd']):>11s} | {fmt_vnd_m(hy['tco_3y_vnd']):>11s} | {hy['cost_per_1000_queries_vnd']:>10,d}")
        print(f"  {'C. Full Cloud Managed':<26s} | {fmt_vnd_m(cl['capex_vnd']):>10s} | {fmt_vnd_m(cl['opex_vnd_month']):>11s} | {fmt_vnd_m(cl['tco_1y_vnd']):>11s} | {fmt_vnd_m(cl['tco_3y_vnd']):>11s} | {cl['cost_per_1000_queries_vnd']:>10,d}")
        print(f"  -> De xuat On-Premise : {op['recommended_hardware']} ({op['recommended_llm']})")
        print(f"  -> De xuat Hybrid     : {hy['recommended_hardware']}")
        print(f"  -> De xuat Full Cloud : {cl['recommended_architecture']} (${cl['opex_usd_month']:.1f}/thang)")
        if op["breakeven_vs_cloud_months"] is not None:
            print(f"  -> Diem hoa von On-Premise so voi Full Cloud: sau ~{op['breakeven_vs_cloud_months']} thang van hanh.")

    print("\n" + "=" * 102)


def main():
    parser = argparse.ArgumentParser(description="Tinh toan dinh co tai nguyen & chi phi ha tang trien khai MRAG.")
    parser.add_argument("--usd-vnd", type=float, default=PRICING_DEFAULTS["usd_to_vnd"], help="Ty gia USD/VND")
    parser.add_argument("--elec-vnd", type=float, default=PRICING_DEFAULTS["electricity_vnd_per_kwh"], help="Gia dien VND/kWh")
    parser.add_argument("--no-docker", action="store_true", help="Bo qua buoc goi docker stats")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT_JSON), help="Duong dan xuat file JSON ket qua")
    args = parser.parse_args()

    pricing = dict(PRICING_DEFAULTS)
    pricing["usd_to_vnd"] = args.usd_vnd
    pricing["electricity_vnd_per_kwh"] = args.elec_vnd

    docker_stats = {"docker_running": False, "containers": [], "total_ram_mb": 0.0} if args.no_docker else measure_live_docker_stats()
    disk_stats = measure_local_disk_footprint()
    savings = compute_lakehouse_savings()
    results = [evaluate_scenario(sc, pricing) for sc in DEFAULT_SCENARIOS]

    print_report(docker_stats, disk_stats, savings, results)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "pricing_assumptions": pricing,
        "measured_baseline": MEASURED_BASELINE,
        "live_docker_stats": docker_stats,
        "local_disk_footprint": disk_stats,
        "lakehouse_savings": savings,
        "deployment_scenarios": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[OK] Da luu bao cao chi phi ha tang tai: {out_path}")


if __name__ == "__main__":
    main()
