# create_index.py
import psycopg2
from dotenv import load_dotenv
import os

load_dotenv()

conn = psycopg2.connect(
    host=os.getenv("DB_HOST"),
    port=os.getenv("DB_PORT"),
    dbname=os.getenv("DB_NAME"),
    user=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
)
cur = conn.cursor()

# Create the HNSW index
# vector_cosine_ops = search by cosine similarity
cur.execute("""
    CREATE INDEX IF NOT EXISTS docs_embedding_idx
    ON documents
    USING hnsw (embedding vector_cosine_ops)
    WITH (
        m = 16,              -- max connections per node (accuracy vs. memory trade-off)
        ef_construction = 64 -- search width during build (higher = more accurate, slower build)
    );
""")

conn.commit()
print("Index created")