# setup_db.py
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

# Enable the pgvector extension (only needed the first time)
cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

# Create the documents table
# vector(768) is the dimension of text-embedding-004
cur.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        id          SERIAL PRIMARY KEY,
        title       TEXT NOT NULL,
        body        TEXT NOT NULL,
        category    TEXT,
        created_at  TIMESTAMP DEFAULT NOW(),
        embedding   vector(768)
    );
""")

conn.commit()
cur.close()
conn.close()

print("Table created")