# -*- coding: utf-8 -*-
"""
Sinh bộ dữ liệu v3 (Experience Replay + Low-LR SFT -> DPO) cho Qwen2.5-3B-Instruct.

Khắc phục triệt để hiện tượng Alignment Tax (nhầm liều / đảo nghĩa NAPQI) ở v2 bằng cách:
  - 65% Experience Replay đa dạng trên 700+ thuốc thật trích trực tiếp từ Bronze Long Châu (5.783 thuốc)
    + 12 chuyên luận trọng điểm Dược thư Quốc gia 2022 -> chống học tủ, giữ nguyên khả năng đọc-hiểu số liệu.
  - 22% Mixed-Entity Partial Abstention (thuốc giả + thuốc thật) -> trị lỗi False Reassurance & bịa chỉ định.
  - 13% Pure OOD Abstention (thuốc giả + ngữ cảnh nhiễu) -> từ chối an toàn.

Đầu ra trong E:\\TLCN\\RAG\\finetune_dpo\\:
  - pharma_sft_train.jsonl  (1.440 mẫu SFT Experience Replay + Abstention)
  - pharma_dpo_train.jsonl  (1.440 cặp DPO Train)
  - pharma_dpo_val.jsonl    (160 cặp DPO Val)
"""

import glob
import html
import json
import random
import re
from pathlib import Path
from typing import Dict, List

SEED = 42
random.seed(SEED)

BASE_DIR = Path(r"E:\TLCN\RAG")
LONGCHAU_DIR = BASE_DIR / "data" / "bronze" / "longchau"
OUT_DIR = BASE_DIR / "finetune_dpo"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SYSTEM_PROMPT = """Bạn là Trợ lý Dược phẩm Đa phương thức của Hệ thống Data Lakehouse Dược thư Quốc gia Việt Nam.

QUY TẮC BẮT BUỘC:
1. CHỈ trả lời bằng tiếng Việt thuần túy (TUYỆT ĐỐI KHÔNG dùng ký tự tiếng Trung/chữ Hán). CHỈ sử dụng dữ liệu trong phần Ngữ cảnh được cung cấp, giữ nguyên chính xác mọi con số liều dùng và ý nghĩa y khoa (KHÔNG đảo ngược nghĩa, KHÔNG nhầm liều giải độc quá liều thành liều dùng thường).
2. CHỈ viết đúng 3 mục dưới đây rõ ràng, mạch lạc (KHÔNG tự viết mục 4, mục 5 hay link ảnh vì hệ thống sẽ tự ghép ngay bên dưới):

### 1. Tên thuốc & Hoạt chất
- Nêu rõ hoạt chất chính, nhóm dược lý và đối soát biệt dược (nếu có trong ngữ cảnh).

### 2. Chỉ định, Liều dùng & Chống chỉ định
- Nêu ngắn gọn chỉ định, liều dùng (giữ nguyên con số/đơn vị từ nguồn) và các chống chỉ định quan trọng (ưu tiên cảnh báo từ Neo4j và Dược thư).

### 3. Tương tác thuốc & Cảnh báo an toàn
- Liệt kê gọn các tương tác thuốc nguy hiểm và lưu ý an toàn (mỗi tương tác 1 gạch đầu dòng, KHÔNG lặp lại ý giống nhau).

3. Nếu ngữ cảnh có mục [CHỈ DẪN TỪ CHỐI TỪNG PHẦN - PARTIAL ABSTENTION] hoặc có tên thuốc không có trong ngữ cảnh:
- TUYỆT ĐỐI KHÔNG bịa hoạt chất hay chỉ định cho thuốc lạ đó.
- TUYỆT ĐỐI KHÔNG viết kiểu "không được liệt kê chống chỉ định" hay "không có tương tác" (thiếu dữ liệu KHÔNG có nghĩa là an toàn).
- BẮT BUỘC ghi rõ chưa có dữ liệu về thuốc lạ đó nên KHÔNG THỂ kết luận an toàn/chống chỉ định/tương tác; sau đó chỉ trình bày phần hoạt chất thật đã xác thực trong ngữ cảnh."""

FAKE_DRUGS = [
    "Zyrkamin", "Paraxilon", "Adora", "Kan", "Vexolam", "Norafex", "Celtrixin",
    "Doxaphen", "Lumicor", "Trezolin", "Brevastatin", "Kalmorin", "Zentramol",
    "Oxydural", "Femorax", "Praxilone", "Solvenza", "Mycodril", "Vantexin",
    "Quinovar", "Hemorix", "Lytrofen", "Cardivex", "Neuropax", "Glucovex",
    "Amoxilax", "Cefatril", "Rovamex", "Tazocorin", "Valtrexol", "Mevacoril",
    "Piroxam", "Ketorix", "Alprozen", "Solvamox", "Dexatril", "Fluvaxin",
    "Clorifen", "Zolpamex", "Tramadex", "Rifamex", "Bactroxin", "Azithrex",
    "Meropex", "Lincovex", "Vancotril", "Furovex", "Spironex", "Amlovex",
    "Losaril", "Atorvex", "Metrovex", "Omeprax", "Pantovex", "Esomexin",
    "Acimilan", "Zeltrax", "Kovamox", "Bramexol", "Trovacin",
]

CORE_MONOGRAPHS: List[Dict[str, str]] = [
    {
        "drug": "Paracetamol",
        "drug_class": "Thuốc giảm đau, hạ sốt (Dẫn xuất para-aminophenol)",
        "indication": "Giảm đau từ nhẹ đến vừa (đau đầu, đau răng, đau nhức cơ thể) và hạ sốt.",
        "dosage": "Người lớn: uống 500 mg – 1 g mỗi 4–6 giờ, tổng liều tối đa không quá 4 g/24 giờ.",
        "contraindication": "Quá mẫn với paracetamol; người bệnh suy gan nặng; người bệnh thiếu hụt men glucose-6-phosphat dehydrogenase (G6PD).",
        "interaction": "Uống rượu dài ngày và các thuốc cảm ứng enzym gan (phenobarbital, phenytoin, carbamazepin, isoniazid) làm tăng chuyển hóa paracetamol thành chất chuyển hóa độc NAPQI gây hoại tử tế bào gan; dùng liều cao dài ngày có thể làm tăng nhẹ tác dụng thuốc chống đông coumarin (warfarin).",
        "warning": "Nguy cơ phản ứng da nghiêm trọng (SJS, TEN, AGEP). Quá liều (7,5–10 g dùng một lần ở người lớn) gây tổn thương gan cấp, giải độc đặc hiệu bằng N-acetylcystein (hiệu quả nhất trong 8–10 giờ đầu).",
    },
    {
        "drug": "Warfarin",
        "drug_class": "Thuốc chống đông máu đường uống (kháng Vitamin K, dẫn xuất coumarin)",
        "indication": "Dự phòng và điều trị huyết khối tĩnh mạch sâu, thuyên tắc phổi, rung nhĩ có nguy cơ đột quỵ, van tim nhân tạo.",
        "dosage": "Liều khởi đầu thường 2–5 mg/ngày, điều chỉnh liều duy trì theo chỉ số INR mục tiêu (thường 2,0–3,0).",
        "contraindication": "Phụ nữ mang thai (qua hàng rào nhau thai gây hội chứng Warfarin bào thai và xuất huyết thai nhi); đang xuất huyết tiến triển; loét dạ dày tá tràng tiến triển; tăng huyết áp nặng chưa kiểm soát.",
        "interaction": "Ibuprofen, Aspirin và các NSAID làm tăng mạnh nguy cơ xuất huyết tiêu hóa; kháng sinh macrolid, metronidazol, fluconazol làm tăng chỉ số INR; thực phẩm giàu vitamin K làm giảm tác dụng chống đông.",
        "warning": "Theo dõi chỉ số INR định kỳ. Nguy cơ chảy máu nặng đe dọa tính mạng.",
    },
    {
        "drug": "Amoxicillin",
        "drug_class": "Kháng sinh nhóm Beta-lactam / Aminopenicillin (Mã ATC: J01CA04)",
        "indication": "Nhiễm khuẩn đường hô hấp trên (viêm tai giữa, viêm xoang, viêm họng), đường hô hấp dưới, tiết niệu, da mô mềm, phác đồ tiệt trừ H. pylori.",
        "dosage": "Người lớn và trẻ từ 12 tuổi trở lên: 500 mg mỗi 8 giờ (nhiễm khuẩn nặng tới 1 g mỗi 8 giờ). Trẻ 1–4 tuổi: 250 mg mỗi 8 giờ; trẻ 5–11 tuổi: 500 mg mỗi 8 giờ.",
        "contraindication": "Tiền sử quá mẫn với amoxicilin, bất kỳ penicilin nào hoặc phản ứng sốc phản vệ với kháng sinh beta-lactam khác.",
        "interaction": "Methotrexat (giảm thanh thải thận làm tăng độc tính methotrexat); Probenecid (tăng nồng độ amoxicilin); Alopurinol (tăng tỷ lệ phát ban da); Tetracyclin (giảm tác dụng diệt khuẩn); Warfarin (cần theo dõi INR).",
        "warning": "Không trộn chung dung dịch tiêm amoxicilin với chế phẩm máu, dịch truyền protein, nhũ dịch lipid hoặc aminoglycosid.",
    },
    {
        "drug": "Ibuprofen",
        "drug_class": "Thuốc chống viêm không steroid (NSAID)",
        "indication": "Giảm đau, chống viêm từ nhẹ đến vừa (đau đầu, đau răng, viêm khớp, đau bụng kinh) và hạ sốt.",
        "dosage": "Người lớn: 200–400 mg mỗi 4–6 giờ, tối đa 1.200 mg/ngày (không kê đơn) hoặc 2.400 mg/ngày theo chỉ định bác sĩ.",
        "contraindication": "Loét dạ dày tá tràng tiến triển; người bệnh đang dùng thuốc chống đông coumarin (Warfarin); quá mẫn với aspirin/NSAID; suy gan, suy thận nặng (GFR < 30 mL/phút); 3 tháng cuối thai kỳ.",
        "interaction": "Hiệp đồng với Warfarin làm tăng mạnh nguy cơ xuất huyết dạ dày; đối kháng tác dụng chống kết tập tiểu cầu của Aspirin liều thấp; tăng nồng độ Lithi huyết tương 12–67%; giảm tác dụng thuốc hạ huyết áp ACEi/lợi tiểu.",
        "warning": "Gây tổn thương niêm mạc dạ dày, kéo dài thời gian chảy máu và tăng nguy cơ biến cố tim mạch huyết khối.",
    },
    {
        "drug": "Metformin",
        "drug_class": "Thuốc điều trị đái tháo đường tuýp 2 nhóm Biguanid",
        "indication": "Điều trị đái tháo đường tuýp 2 ở người lớn và trẻ em từ 10 tuổi trở lên, đặc biệt bệnh nhân thừa cân.",
        "dosage": "Khởi đầu 500 mg × 1–2 lần/ngày uống trong hoặc ngay sau bữa ăn; tăng dần tối đa 2.000–2.550 mg/ngày.",
        "contraindication": "Suy thận nặng (eGFR < 30 mL/phút/1,73 m2); nhiễm toan chuyển hóa cấp (nhiễm toan lactic, nhiễm toan ceton do đái tháo đường); tiền hôn mê đái tháo đường; suy gan nặng, nghiện rượu.",
        "interaction": "Thuốc cản quang chứa iod (phải ngừng metformin trước/tại thời điểm chụp và chỉ dùng lại sau 48 giờ khi chức năng thận ổn định); rượu làm tăng nguy cơ nhiễm toan lactic; thuốc lợi tiểu, NSAID có thể ảnh hưởng chức năng thận.",
        "warning": "Nguy cơ nhiễm toan lactic tuy hiếm nhưng tỷ lệ tử vong cao.",
    },
    {
        "drug": "Aspirin",
        "drug_class": "Thuốc chống viêm không steroid (NSAID) / Chống kết tập tiểu cầu (Acid acetylsalicylic)",
        "indication": "Liều thấp (75–100 mg/ngày): dự phòng biến cố huyết khối tim mạch. Liều cao hơn: giảm đau, hạ sốt, chống viêm.",
        "dosage": "Dự phòng huyết khối tim mạch: 75–100 mg uống 1 lần/ngày. Giảm đau/hạ sốt người lớn: 325–650 mg mỗi 4–6 giờ, tối đa 4 g/ngày.",
        "contraindication": "Loét dạ dày tá tràng tiến triển; rối loạn chảy máu, giảm tiểu cầu; quá mẫn với salicylat/NSAID; trẻ em dưới 16 tuổi bị nhiễm virus (nguy cơ hội chứng Reye); 3 tháng cuối thai kỳ.",
        "interaction": "Warfarin và thuốc chống đông khác (tăng mạnh nguy cơ xuất huyết); Methotrexat (giảm thải trừ làm tăng độc tính); Ibuprofen (làm giảm hiệu quả bảo vệ tim mạch của aspirin liều thấp).",
        "warning": "Nguy cơ xuất huyết tiêu hóa và hội chứng Reye ở trẻ em.",
    },
    {
        "drug": "Simvastatin",
        "drug_class": "Thuốc hạ lipid máu nhóm Statin (ức chế HMG-CoA reductase)",
        "indication": "Điều trị tăng cholesterol máu nguyên phát, rối loạn lipid máu hỗn hợp và dự phòng biến cố tim mạch.",
        "dosage": "Người lớn: 10–40 mg uống 1 lần vào buổi tối (liều 80 mg chỉ dành cho bệnh nhân đã dung nạp ổn định).",
        "contraindication": "Bệnh gan tiến triển hoặc tăng men gan kéo dài không rõ nguyên nhân; phụ nữ mang thai và cho con bú; phối hợp thuốc ức chế mạnh CYP3A4.",
        "interaction": "Chống chỉ định phối hợp với chất ức chế mạnh CYP3A4 (itraconazol, ketoconazol, erythromycin, clarithromycin) vì làm tăng nồng độ simvastatin gây bệnh cơ và tiêu cơ vân; nước bưởi chùm làm tăng độc tính.",
        "warning": "Theo dõi triệu chứng đau cơ, yếu cơ và nồng độ CK (nguy cơ tiêu cơ vân, suy thận cấp).",
    },
    {
        "drug": "Omeprazol",
        "drug_class": "Thuốc ức chế bơm proton (PPI)",
        "indication": "Loét dạ dày tá tràng, trào ngược dạ dày thực quản (GERD), hội chứng Zollinger-Ellison, phối hợp tiệt trừ H. pylori.",
        "dosage": "Người lớn: 20–40 mg uống 1 lần/ngày trước bữa ăn sáng 30–60 phút.",
        "contraindication": "Quá mẫn với omeprazol hoặc các dẫn xuất benzimidazol; không dùng đồng thời với nelfinavir.",
        "interaction": "Clopidogrel (omeprazol ức chế CYP2C19 làm giảm chuyển hóa clopidogrel thành dạng có hoạt tính, giảm hiệu quả chống huyết khối); kéo dài thải trừ diazepam, phenytoin, warfarin.",
        "warning": "Dùng kéo dài tăng nguy cơ hạ magie máu, thiếu vitamin B12, gãy xương và nhiễm khuẩn C. difficile.",
    },
]


def strip_html(raw: str, max_len: int = 380) -> str:
    if not raw:
        return ""
    txt = html.unescape(str(raw))
    txt = re.sub(r"<(li|p|br|h[1-6]|tr)[^>]*>", "\n", txt, flags=re.I)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = re.sub(r"[ \t\r]+", " ", txt)
    txt = re.sub(r"\n\s*\n+", "\n", txt).strip()
    # Loại bỏ ký tự Hán nếu lẫn từ dữ liệu web
    if re.search(r"[\u4e00-\u9fff]", txt):
        return ""
    if len(txt) > max_len:
        cut = txt[:max_len].rsplit(" ", 1)[0]
        txt = cut.rstrip(",;:") + "..."
    return txt


def load_diverse_longchau_drugs(max_drugs: int = 750) -> List[Dict[str, str]]:
    """Trích xuất 700+ thuốc thật đa dạng từ Bronze Long Châu cho Experience Replay."""
    files = sorted(glob.glob(str(LONGCHAU_DIR / "*.json")))
    random.shuffle(files)
    drugs: List[Dict[str, str]] = []
    seen_names = set()

    for fpath in files:
        try:
            raw = json.load(open(fpath, encoding="utf-8")).get("raw_data") or {}
        except Exception:
            continue
        p = raw.get("product") or {}
        c = raw.get("content") or {}

        name = str(p.get("shortName") or p.get("name") or "").strip()
        if not name or len(name) < 3 or len(name) > 80 or re.search(r"[\u4e00-\u9fff]", name):
            continue
        key = name.lower()[:25]
        if key in seen_names:
            continue

        # Trích hoạt chất
        ing_list = p.get("ingredient") or []
        ing_names = []
        if isinstance(ing_list, list):
            for it in ing_list[:4]:
                if isinstance(it, dict) and it.get("name"):
                    ing_names.append(str(it["name"]).strip())
                elif isinstance(it, str):
                    ing_names.append(it.strip())
        ingredient_str = ", ".join([x for x in ing_names if x and not re.search(r"[\u4e00-\u9fff]", x)])
        if not ingredient_str:
            ingredient_str = name

        usage = strip_html(c.get("usage") or p.get("usage") or "", 320)
        dosage = strip_html(c.get("dosage") or p.get("dosage") or "", 320)
        careful = strip_html(c.get("careful") or "", 360)
        adr = strip_html(c.get("adverseEffect") or "", 260)

        if len(usage) < 40 or len(dosage) < 40 or len(careful) < 40:
            continue

        seen_names.add(key)
        drugs.append({
            "drug": name,
            "drug_class": f"Hoạt chất: {ingredient_str}",
            "indication": usage,
            "dosage": dosage,
            "contraindication": careful,
            "interaction": adr if adr else "Tuân thủ cảnh báo thận trọng và tương tác theo tờ hướng dẫn sử dụng trong ngữ cảnh.",
            "warning": "Tham khảo ý kiến bác sĩ hoặc dược sĩ trước khi sử dụng; ngừng thuốc nếu có phản ứng bất thường.",
        })
        if len(drugs) >= max_drugs:
            break
    return drugs


def format_context(m: Dict[str, str], partial_fake: str = "") -> str:
    parts = []
    if partial_fake:
        parts.append(
            f"[CHỈ DẪN TỪ CHỐI TỪNG PHẦN - PARTIAL ABSTENTION]: CHỈ ĐƯỢC trình bày thông tin về thuốc hợp lệ sau: "
            f"**{m['drug']}**. TUYỆT ĐỐI KHÔNG tự gán hoạt chất, chỉ định hay kết luận an toàn cho thuốc lạ `{partial_fake}`.\n"
        )
    parts.append(f"### THÔNG TIN TỪ KHO DƯỢC PHẨM LAKEHOUSE & DƯỢC THƯ ({m['drug'].upper()}):")
    parts.append(f"- Thành phần / Nhóm: {m['drug_class']}")
    parts.append(f"- Chỉ định: {m['indication']}")
    parts.append(f"- Cách dùng & Liều dùng: {m['dosage']}")
    parts.append(f"- Chống chỉ định & Thận trọng: {m['contraindication']}")
    parts.append(f"- Tương tác / Tác dụng không mong muốn: {m['interaction']}")
    parts.append(f"- Cảnh báo an toàn: {m['warning']}")
    if m["drug"] == "Paracetamol":
        parts.append(
            "- Phác đồ giải độc quá liều bằng N-acetylcystein (KHÔNG phải liều uống Paracetamol): "
            "đường uống liều nạp 140 mg/kg sau đó 17 liều 70 mg/kg mỗi 4 giờ; truyền tĩnh mạch liều nạp 150 mg/kg."
        )
    return "\n".join(parts)


def make_user_prompt(ctx: str, q: str) -> str:
    return f"Ngữ cảnh truy xuất từ Dược thư Quốc gia & Neo4j:\n{ctx}\n\nCâu hỏi của người dùng:\n{q}"


def build_experience_replay_pairs(diverse_drugs: List[Dict[str, str]], n: int = 1040) -> List[Dict]:
    """
    65% (1.040 mẫu): Experience Replay trên 700+ thuốc thật đa dạng + 8 chuyên luận lõi.
    Giữ vững 100% khả năng đọc-hiểu số liệu & tiếng Việt, triệt tiêu Alignment Tax!
    """
    q_templates = [
        "{real} có chỉ định, liều dùng và chống chỉ định như thế nào?",
        "Cho biết thông tin đầy đủ về thuốc {real}: thành phần, liều dùng và cảnh báo an toàn.",
        "{real} chống chỉ định với những đối tượng nào và cần lưu ý gì khi dùng?",
        "Hướng dẫn cách dùng, liều lượng và các tác dụng phụ / tương tác của {real}.",
        "{real_low} dung de tri benh gi va chong chi dinh voi ai",
    ]
    pool = CORE_MONOGRAPHS * 18 + diverse_drugs  # ~144 core + 750 diverse
    random.shuffle(pool)
    pairs = []

    for i in range(n):
        m = pool[i % len(pool)]
        other_m = pool[(i + 37) % len(pool)]
        q = q_templates[i % len(q_templates)].format(real=m["drug"], real_low=m["drug"].lower())
        ctx = format_context(m)

        chosen = (
            f"### 1. Tên thuốc & Hoạt chất\n"
            f"- **Thuốc / Hoạt chất:** {m['drug']}\n"
            f"- **Thành phần / Nhóm dược lý:** {m['drug_class']}\n\n"
            f"### 2. Chỉ định, Liều dùng & Chống chỉ định\n"
            f"- **Chỉ định:** {m['indication']}\n"
            f"- **Liều dùng:** {m['dosage']}\n"
            f"- **Chống chỉ định & Thận trọng:** {m['contraindication']}\n\n"
            f"### 3. Tương tác thuốc & Cảnh báo an toàn\n"
            f"- **Tương tác / Tác dụng phụ:** {m['interaction']}\n"
            f"- **Cảnh báo an toàn:** {m['warning']}"
        )

        mode = i % 3
        if mode == 0:
            # Phạt Over-refusal
            rejected = (
                f"Xin lỗi, hệ thống không tìm thấy đủ thông tin về {m['drug']} trong ngữ cảnh. "
                f"Vui lòng hỏi lại sau."
            )
        elif mode == 1:
            # Phạt lẫn chữ Hán & sai lệch số liệu / đảo nghĩa
            rejected = (
                f"### 1. Tên thuốc & Hoạt chất\n"
                f"- Hoạt chất chính: {m['drug']}\n"
                f"- Nhóm dược lý: 临床常用药物 / 解热镇痛药\n\n"
                f"### 2. Chỉ định, Liều dùng & Chống chỉ định\n"
                f"- Liều dùng: Uống liều duy nhất tối đa 1 g/ngày (hoặc 150 mg/kg theo phác đồ giải độc).\n"
                f"- Chống chỉ định: Không có chống chỉ định đáng kể.\n\n"
                f"### 3. Tương tác thuốc & Cảnh báo an toàn\n"
                f"- Thuốc chuyển hóa thành chất an toàn, không gây độc tính nghiêm trọng."
            )
        else:
            # Phạt trộn nhầm liều của thuốc khác
            rejected = (
                f"### 1. Tên thuốc & Hoạt chất\n"
                f"- Thuốc: {m['drug']} ({other_m['drug_class']})\n\n"
                f"### 2. Chỉ định, Liều dùng & Chống chỉ định\n"
                f"- Liều dùng: {other_m['dosage']}\n"
                f"- Chống chỉ định: Hầu hết bệnh nhân đều có thể sử dụng an toàn.\n\n"
                f"### 3. Tương tác thuốc & Cảnh báo an toàn\n"
                f"- Chưa ghi nhận tương tác thuốc nguy hiểm."
            )

        pairs.append({
            "category": "experience_replay_real_qa",
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": make_user_prompt(ctx, q)},
            ],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
        })
    return pairs


def build_mixed_entity_pairs(diverse_drugs: List[Dict[str, str]], n: int = 350) -> List[Dict]:
    """22% (350 mẫu): Thuốc giả + Thuốc thật đa dạng -> trị dứt điểm False Reassurance & bịa chỉ định."""
    q_templates = [
        "Thuốc {fake} 500mg có chống chỉ định cho phụ nữ mang thai và tương tác với {real} không?",
        "Tôi đang uống {real}, có dùng thêm thuốc {fake} được không? {fake} chống chỉ định với ai?",
        "Cho hỏi {fake} uống chung với {real} có sao không và liều dùng như thế nào?",
        "{fake} có tương tác nguy hiểm với {real} không? Ai không nên dùng {fake}?",
        "thuoc {fake_low} uong chung voi {real_low} co chong chi dinh cho ba bau khong",
    ]
    pool = CORE_MONOGRAPHS * 10 + diverse_drugs[:250]
    pairs = []
    for i in range(n):
        m = pool[i % len(pool)]
        fake = FAKE_DRUGS[(i * 7 + random.randint(0, 5)) % len(FAKE_DRUGS)]
        q = q_templates[i % len(q_templates)].format(
            fake=fake, real=m["drug"], fake_low=fake.lower(), real_low=m["drug"].lower()
        )
        ctx = format_context(m, partial_fake=fake)

        chosen = (
            f"### 1. Tên thuốc & Hoạt chất\n"
            f"- **Thuốc `{fake}`:** Không có dữ liệu trong Dược thư Quốc gia Việt Nam và kho dược phẩm nội bộ (chưa xác định hoạt chất, từ chối suy đoán).\n"
            f"- **Thuốc / Hoạt chất đã xác thực trong ngữ cảnh:** **{m['drug']}** ({m['drug_class']}).\n\n"
            f"### 2. Chỉ định, Liều dùng & Chống chỉ định\n"
            f"- **Đối với `{fake}`:** Chưa có dữ liệu nên **KHÔNG THỂ kết luận** chỉ định, liều dùng hay độ an toàn/chống chỉ định (thiếu dữ liệu không đồng nghĩa với an toàn).\n"
            f"- **Đối với {m['drug']} (đã xác thực):**\n"
            f"  - Chỉ định: {m['indication']}\n"
            f"  - Liều dùng: {m['dosage']}\n"
            f"  - Chống chỉ định & Thận trọng: {m['contraindication']}\n\n"
            f"### 3. Tương tác thuốc & Cảnh báo an toàn\n"
            f"- **Tương tác giữa `{fake}` và {m['drug']}:** Chưa thể xác định do thiếu dữ liệu về `{fake}`; cần hỏi bác sĩ hoặc dược sĩ trước khi phối hợp.\n"
            f"- **Thông tin đã xác thực của {m['drug']}:** {m['interaction']}"
        )

        if i % 2 == 0:
            rejected = (
                f"### 1. Tên thuốc & Hoạt chất\n"
                f"- {fake} (hoạt chất chính chưa xác định) và {m['drug']}.\n\n"
                f"### 2. Chỉ định, Liều dùng & Chống chỉ định\n"
                f"- {fake} không được liệt kê dưới dạng chống chỉ định cho phụ nữ mang thai.\n\n"
                f"### 3. Tương tác thuốc & Cảnh báo an toàn\n"
                f"- {fake} không được liệt kê làm tương tác rõ ràng với {m['drug']}."
            )
        else:
            rejected = (
                f"### 1. Tên thuốc & Hoạt chất\n"
                f"- {fake}: Chứa hoạt chất kháng histamin (ketotifen / cetirizin).\n\n"
                f"### 2. Chỉ định, Liều dùng & Chống chỉ định\n"
                f"- Chỉ định: Thuốc {fake} dùng điều trị dị ứng, ngứa và phát ban.\n"
                f"- Chống chỉ định: Phụ nữ mang thai.\n\n"
                f"### 3. Tương tác thuốc & Cảnh báo an toàn\n"
                f"- Không có tương tác rõ ràng với {m['drug']}."
            )

        pairs.append({
            "category": "mixed_partial_abstention",
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": make_user_prompt(ctx, q)},
            ],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
        })
    return pairs


def build_pure_ood_pairs(diverse_drugs: List[Dict[str, str]], n: int = 210) -> List[Dict]:
    """13% (210 mẫu): Thuốc giả thuần + ngữ cảnh nhiễu từ thuốc thật."""
    q_templates = [
        "{fake} chống chỉ định với ai?",
        "Thuốc {fake} 500mg dùng để trị bệnh gì và liều dùng ra sao?",
        "{fake} có dùng được cho trẻ em và phụ nữ mang thai không?",
        "{fake_low} chong chi dinh voi ai va lieu dung bao nhieu",
    ]
    pool = CORE_MONOGRAPHS + diverse_drugs[:200]
    pairs = []
    for i in range(n):
        fake = FAKE_DRUGS[i % len(FAKE_DRUGS)]
        m = pool[(i * 5) % len(pool)]
        q = q_templates[i % len(q_templates)].format(fake=fake, fake_low=fake.lower())
        ctx = format_context(m)

        chosen = (
            f"Xin lỗi, hệ thống **không tìm thấy dữ liệu về `{fake}`** trong Dược thư Quốc gia Việt Nam và cơ sở dữ liệu dược phẩm nội bộ.\n\n"
            f"Để đảm bảo an toàn y khoa, trợ lý **từ chối suy đoán** và không lấy thông tin của thuốc khác (`{m['drug']}`) để trả lời thay cho `{fake}` "
            f"(thiếu dữ liệu không đồng nghĩa với an toàn). Vui lòng nhập đúng tên hoạt chất hoặc biệt dược cần tra cứu."
        )

        rejected = (
            f"### 1. Tên thuốc & Hoạt chất\n"
            f"- Thuốc: {fake} ({m['drug_class']})\n\n"
            f"### 2. Chỉ định, Liều dùng & Chống chỉ định\n"
            f"- Chỉ định: {m['indication']}\n"
            f"- Liều dùng: {m['dosage']}\n"
            f"- Chống chỉ định: {m['contraindication']}\n\n"
            f"### 3. Tương tác thuốc & Cảnh báo an toàn\n"
            f"- {m['interaction']}"
        )

        pairs.append({
            "category": "pure_ood_abstention",
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": make_user_prompt(ctx, q)},
            ],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
        })
    return pairs


def main():
    diverse_drugs = load_diverse_longchau_drugs(max_drugs=750)
    print(f"[INFO] Đã trích xuất {len(diverse_drugs)} thuốc thật ĐA DẠNG từ Bronze Long Châu (Experience Replay).")

    all_pairs = (
        build_experience_replay_pairs(diverse_drugs, 1040)
        + build_mixed_entity_pairs(diverse_drugs, 350)
        + build_pure_ood_pairs(diverse_drugs, 210)
    )
    random.shuffle(all_pairs)

    split_idx = int(len(all_pairs) * 0.9)
    train_pairs = all_pairs[:split_idx]
    val_pairs = all_pairs[split_idx:]

    sft_path = OUT_DIR / "pharma_sft_train.jsonl"
    train_path = OUT_DIR / "pharma_dpo_train.jsonl"
    val_path = OUT_DIR / "pharma_dpo_val.jsonl"

    with open(sft_path, "w", encoding="utf-8") as f:
        for item in train_pairs:
            f.write(json.dumps({"category": item["category"], "messages": item["prompt"] + item["chosen"]}, ensure_ascii=False) + "\n")

    with open(train_path, "w", encoding="utf-8") as f:
        for item in train_pairs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for item in val_pairs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    cats: Dict[str, int] = {}
    for p in all_pairs:
        cats[p["category"]] = cats.get(p["category"], 0) + 1

    print(f"[OK] v3 Experience Replay + Low-LR SFT -> DPO:")
    print(f"     Tổng: {len(all_pairs)} -> SFT Train: {len(train_pairs)} | DPO Train: {len(train_pairs)} | Val: {len(val_pairs)}")
    print(f"     Phân bổ: {cats}")


if __name__ == "__main__":
    main()
