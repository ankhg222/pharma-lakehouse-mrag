import argparse
import os
from minio import Minio
from minio.error import S3Error

MINIO_URL = "127.0.0.1:9000"
ACCESS_KEY = "minioadmin"
SECRET_KEY = "minioadmin"

BASE_DATA = r"e:\TLCN\RAG\data"
BRONZE_DIR = os.path.join(BASE_DATA, "bronze")
SILVER_DIR = os.path.join(BASE_DATA, "silver")

client = Minio(
    MINIO_URL,
    access_key=ACCESS_KEY,
    secret_key=SECRET_KEY,
    secure=False,
)


def ensure_bucket(bucket_name):
    if not client.bucket_exists(bucket_name):
        client.make_bucket(bucket_name)
        print(f"Created bucket: {bucket_name}")


def upload_folder(bucket_name, folder_path, max_files=None):
    if not os.path.exists(folder_path):
        return 0

    existing = {obj.object_name for obj in client.list_objects(bucket_name, recursive=True)}
    uploaded = 0

    for root, _, files in os.walk(folder_path):
        for file in files:
            if max_files is not None and uploaded >= max_files:
                return uploaded

            local_path = os.path.join(root, file)
            object_name = os.path.relpath(local_path, folder_path).replace(os.sep, "/")
            if object_name in existing:
                continue

            try:
                client.fput_object(bucket_name, object_name, local_path)
                uploaded += 1
                if uploaded % 200 == 0:
                    print(f"{bucket_name}: uploaded {uploaded} files")
            except S3Error as err:
                print(f"Failed {object_name}: {err}")

    return uploaded


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args()

    ensure_bucket("bronze-zone")
    n_bronze = upload_folder("bronze-zone", BRONZE_DIR, max_files=args.max_files)
    print(f"bronze-zone done: +{n_bronze} files")

    ensure_bucket("silver-zone")
    n_silver = upload_folder("silver-zone", SILVER_DIR)
    print(f"silver-zone done: +{n_silver} files")
