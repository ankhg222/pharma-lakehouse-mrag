import os
import glob
import torch
import pyarrow.parquet as pq
from datetime import datetime
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

BASE_DATA = r'E:\TLCN\RAG\data'
SILVER_TEXT_DIR = os.path.join(BASE_DATA, 'silver', 'text')
GOLD_QDRANT_DB = os.path.join(BASE_DATA, 'gold', 'qdrant_db')

COLLECTION_NAME = "medical_docs"
VECTOR_SIZE = 1024  # Output cua BAAI/bge-m3
BATCH_SIZE = 128    # Giam batch size tranh tran RAM/VRAM

def main():
    print("\n--- BAT DAU TIEN TRINH GOLD (VECTOR QDRANT) ---")
    os.makedirs(GOLD_QDRANT_DB, exist_ok=True)
    
    # 1. Khoi tao Qdrant
    print("1. Ket noi Qdrant Docker (Port 6333)...")
    client = QdrantClient(url="http://localhost:6333")
    collections = [col.name for col in client.get_collections().collections]
    
    if COLLECTION_NAME not in collections:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
        print(f"-> Da tao collection moi: {COLLECTION_NAME}")
    else:
        print(f"-> Collection '{COLLECTION_NAME}' dang ton tai. Se tiep tuc nap them (RESUME).")

    # 2. Load Model 
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n2. Load Embedding Model (BGE-M3) tren {device.upper()}...")
    try:
        model = SentenceTransformer(r"E:\TLCN\RAG\bge-m3-med-vi", device=device)
    except:
        print("-> Khong tim thay model fine-tune, dung tam model goc...")
        model = SentenceTransformer("BAAI/bge-m3", device=device)
    
    # 3. Quet File Parquet
    parquet_files = sorted(glob.glob(os.path.join(SILVER_TEXT_DIR, "*.parquet")))
    if not parquet_files:
        print("-> Khong tim thay file Parquet trong Silver!")
        return
        
    print(f"\n3. Bat dau ma hoa 250,000+ chunks vao Qdrant...")
    total_inserted = 0
    
    checkpoint_file = os.path.join(BASE_DATA, 'gold', 'checkpoint.txt')
    processed_files = set()
    if os.path.exists(checkpoint_file):
        with open(checkpoint_file, 'r') as f:
            processed_files = set(f.read().splitlines())

    for fpath in parquet_files:
        fname = os.path.basename(fpath)
        if fname in processed_files:
            print(f"\n>> [SKIP] Da xu ly xong tu truoc: {fname}")
            continue
            
        print(f"\n>> Dang xu ly: {fname}")
        
        table = pq.read_table(fpath)
        df = table.to_pandas()
        
        # Tao batches
        for start_idx in tqdm(range(0, len(df), BATCH_SIZE), desc=fname):
            batch_df = df.iloc[start_idx : start_idx + BATCH_SIZE]
            
            contents = batch_df['content'].tolist()
            ids = batch_df['chunk_id'].tolist()
            
            # Encode Text to Vectors
            embeddings = model.encode(contents, batch_size=32, show_progress_bar=False)
            
            # Chuan bi Points day vao Qdrant
            points = []
            for i, row in enumerate(batch_df.to_dict('records')):
                points.append(PointStruct(
                    id=row['chunk_id'], # Phai map chunk_id ve int/UUID hoac de Qdrant tu sinh (Neu dung UUID string)
                    vector=embeddings[i].tolist(),
                    payload={
                        "chunk_id": str(row['chunk_id']),
                        "content": str(row['content']),
                        "source_name": str(row['source_name']),
                        "source_url": str(row['source_url']),
                        "source_title": str(row['source_title']),
                        "trust_score": float(row['trust_score']),
                        "domain": str(row['domain'])
                    }
                ))
            
            # Upsert
            import uuid
            # Qdrant bat buoc ID la Int hoac UUID. Ta se bam chunk_id thanh UUID.
            for p in points:
                p.id = str(uuid.uuid5(uuid.NAMESPACE_DNS, p.payload['chunk_id']))
                
            client.upsert(
                collection_name=COLLECTION_NAME,
                points=points
            )
            total_inserted += len(points)
            
        # Ghi log checkpoint khi xong toan bo file Parquet nay
        with open(checkpoint_file, 'a') as f:
            f.write(fname + '\n')
            
    print(f"\n--- THANH CONG! Da day {total_inserted:,} chunks vao Qdrant ---")

if __name__ == "__main__":
    main()



