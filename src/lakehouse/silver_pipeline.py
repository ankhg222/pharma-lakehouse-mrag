import os
import shutil
import json
import re
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from datetime import datetime
from bs4 import BeautifulSoup

def clean_html(html_str):
    if not html_str: return ""
    try:
        soup = BeautifulSoup(html_str, "html.parser")
        return soup.get_text(separator=' ', strip=True)
    except:
        return str(html_str)

def semantic_chunking(text, max_chars=1000):
    chunks = []
    current_chunk = ""
    # Tách theo dòng mới trước (đoạn văn)
    paragraphs = [p.strip() for p in text.split('\n') if p.strip()]
    for p in paragraphs:
        if len(p) > max_chars:
            p = p.replace('. ', '.<SPLIT>').replace('! ', '!<SPLIT>').replace('? ', '?<SPLIT>')
            sentences = p.split('<SPLIT>')
        else:
            sentences = [p]
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence: continue
            if len(sentence) > max_chars:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = ""
                for i in range(0, len(sentence), max_chars):
                    chunks.append(sentence[i:i+max_chars])
                continue
            if len(current_chunk) + len(sentence) + 1 <= max_chars:
                current_chunk += sentence + " "
            else:
                if current_chunk: chunks.append(current_chunk.strip())
                current_chunk = sentence + " "
    if current_chunk: chunks.append(current_chunk.strip())
    return chunks

BASE_DATA    = r'E:\TLCN\RAG\data'
BASE_BRONZE  = os.path.join(BASE_DATA, 'bronze')
PAGE_IMAGES  = os.path.join(BASE_DATA, 'page_images')
BASE_SILVER  = os.path.join(BASE_DATA, 'silver')
SILVER_TEXT  = os.path.join(BASE_SILVER, 'text')
SILVER_IMAGE = os.path.join(BASE_SILVER, 'image')

BATCH_SIZE      = 5000
MAX_CHUNK_CHARS = 3000

source_config = {
    'msd':           {'trust_score': 0.95, 'domain': 'clinical_medicine'},
    'thuocbietduoc': {'trust_score': 1.0,  'domain': 'pharmacology'},
    'pharmacity':    {'trust_score': 0.75, 'domain': 'commercial_pharmacy'},
    'longchau':      {'trust_score': 0.75, 'domain': 'commercial_pharmacy'},
}

SCHEMA = pa.schema([
    ('chunk_id',     pa.string()),
    ('content',      pa.string()),
    ('context_path', pa.string()),
    ('source_url',   pa.string()),
    ('source_title', pa.string()),
    ('trust_score',  pa.float32()),
    ('domain',       pa.string()),
    ('source_name',  pa.string()),
    ('modality',     pa.string()),
    ('ingestion_ts', pa.string()),
])

if os.path.exists(BASE_SILVER):
    shutil.rmtree(BASE_SILVER)
os.makedirs(SILVER_TEXT,  exist_ok=True)
os.makedirs(SILVER_IMAGE, exist_ok=True)
print("1. Da don dep va tao lai silver/\n")

def flush(buf, idx):
    out = os.path.join(SILVER_TEXT, f'text_part_{idx:03d}.parquet')
    df  = pd.DataFrame(buf)
    df['trust_score'] = df['trust_score'].astype('float32')
    pq.write_table(pa.Table.from_pandas(df, schema=SCHEMA), out, compression='snappy')
    print(f"  -> Ghi {os.path.basename(out)} ({len(buf):,} chunks)")
    return idx + 1

print("[1/3] Xu ly Text (Semantic Chunking + Batch Write)...")
ts       = datetime.now().isoformat()
buffer   = []
part_idx = 0
files_ok = files_skip = 0
total_chunks = 0

for root, dirs, files in os.walk(BASE_BRONZE):
    src = None
    for key in source_config:
        if (os.sep + key) in root.lower() or ('/' + key) in root.lower():
            src = key
            break
    if src is None: continue
    cfg = source_config[src]

    for fname in files:
        if not fname.endswith('.json'): continue
        fpath = os.path.join(root, fname)

        try:
            with open(fpath, 'r', encoding='utf-8', errors='ignore') as f:
                raw_content = f.read().strip()
                if not raw_content: continue
                data = json.loads(raw_content)

            chunks = []
            
            # Hàm đệ quy bới rác tìm vàng (Tìm tất cả các cục Text bị giấu)
            def extract_text(obj):
                extracted = ""
                if isinstance(obj, str):
                    if obj.startswith('{') or obj.startswith('['):
                        try:
                            return extract_text(json.loads(obj))
                        except:
                            pass
                    extracted = obj
                elif isinstance(obj, dict):
                    # Ưu tiên lấy từ các field chứa content y khoa
                    candidates = ['html_content', 'content', 'description', 'text', 'shortDescription']
                    for k in candidates:
                        if k in obj and obj[k]:
                            extracted += str(obj[k]) + " "
                    # Nếu vẫn trống thì vét hết
                    if not extracted:
                        for v in obj.values():
                            extracted += extract_text(v) + " "
                elif isinstance(obj, list):
                    for item in obj:
                        extracted += extract_text(item) + " "
                return extracted.strip()

            # Bóc tách Data thô từ MSD, Long Chau, Pharmacity
            if isinstance(data, list):
                for idx, item in enumerate(data):
                    raw = extract_text(item)
                    raw = clean_html(raw)
                    if raw and raw != 'None':
                        chunks.append({
                            'chunk_id': f"{fname}_{idx}", 
                            'content': raw,
                            'context_path': item.get('title',''),
                            'source_url':   item.get('url', item.get('source_url', '')),
                            'source_title': item.get('title','')
                        })
            elif isinstance(data, dict):
                # Xử lý cục raw_data thâm độc của Pharmacity / Long Chau
                if 'raw_data' in data:
                    raw = extract_text(data['raw_data'])
                else:
                    raw = extract_text(data)
                
                raw = clean_html(raw)
                if raw and raw != 'None':
                    chunks = [{'chunk_id': fname, 'content': raw,
                               'context_path': data.get('title',''),
                               'source_url':   data.get('url', data.get('source_url', '')),
                               'source_title': data.get('title','')}]
            
            if not chunks:
                continue

            for c in chunks:
                text = str(c.get('content', '')).strip()
                if not text: continue
                
                semantic_chunks = semantic_chunking(text, max_chars=1000)
                
                for idx, chunk_text in enumerate(semantic_chunks):
                    buffer.append({
                        'chunk_id':     f"{str(c.get('chunk_id', fname))}_{idx}",
                        'content':      chunk_text,
                        'context_path': str(c.get('context_path', '')),
                        'source_url':   str(c.get('source_url', '')),
                        'source_title': str(c.get('source_title', '')),
                        'trust_score':  cfg['trust_score'],
                        'domain':       cfg['domain'],
                        'source_name':  src,
                        'modality':     'text',
                        'ingestion_ts': ts,
                    })

            files_ok += 1
            if files_ok % 500 == 0:
                print(f"  [{files_ok:,} files OK | {len(buffer):,} chunks trong buffer]")

            if len(buffer) >= BATCH_SIZE:
                part_idx = flush(buffer, part_idx)
                total_chunks += len(buffer)
                buffer = []
        except Exception as e:
            files_skip += 1

if buffer:
    part_idx = flush(buffer, part_idx)
    total_chunks += len(buffer)

print(f"\nText xong: {files_ok:,} files OK | {files_skip:,} bo qua | {total_chunks:,} chunks")

print("\n[2/3] Xu ly Anh Duoc Thu...")
img_records = []
ts2 = datetime.now().isoformat()

if os.path.exists(PAGE_IMAGES):
    for f in sorted(os.listdir(PAGE_IMAGES)):
        if f.lower().endswith(('.png', '.jpg', '.jpeg')):
            page = os.path.splitext(f)[0].split('_')[-1]
            img_records.append({
                'image_id':    f'duoc_thu_{page}',
                'file_path':   os.path.join(PAGE_IMAGES, f),
                'file_name':   f,
                'source_name': 'duoc_thu',
                'trust_score': 1.0,
                'domain':      'pharmacology',
                'modality':    'image',
                'ingestion_ts': ts2,
            })
    if img_records:
        out_img = os.path.join(SILVER_IMAGE, 'image_index.parquet')
        pd.DataFrame(img_records).to_parquet(out_img, engine='pyarrow', compression='snappy', index=False)
        print(f"-> Image: {len(img_records):,} anh -> image_index.parquet")
else:
    print("Khong tim thay page_images/")

silver_size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(BASE_SILVER) for f in fs)
print(f"\n[3/3] Tom tat:")
print(f"  Chunks text : {total_chunks:,}")
print(f"  Anh         : {len(img_records):,}")
print(f"  Dung luong  : {silver_size/1024/1024:.1f} MB")
print("\nPIPELINE TANG SILVER HOAN THANH!")
