# migrate_to_supabase.py
import psycopg2
from dotenv import load_dotenv
import os

load_dotenv()

# ── Connect to the local DB ───────────────────────────────────
local_conn = psycopg2.connect(
    host=os.getenv("DB_HOST"),
    port=os.getenv("DB_PORT"),
    dbname=os.getenv("DB_NAME"),
    user=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
)
local_cur = local_conn.cursor()

# ── Connect to Supabase ───────────────────────────────────────
supa_conn = psycopg2.connect(
    host=os.getenv("SUPABASE_HOST"),
    port=os.getenv("SUPABASE_PORT"),
    dbname=os.getenv("SUPABASE_DB"),
    user=os.getenv("SUPABASE_USER"),
    password=os.getenv("SUPABASE_PASSWORD"),
    sslmode="require",  # Supabase requires SSL
)
supa_cur = supa_conn.cursor()

# ── Fetch the local data ──────────────────────────────────────
local_cur.execute("SELECT title, body, category, embedding FROM documents;")
rows = local_cur.fetchall()
print(f"Documents to migrate: {len(rows)}")

# ── Insert into Supabase ──────────────────────────────────────
for row in rows:
    title, body, category, embedding = row
    supa_cur.execute("""
        INSERT INTO documents (title, body, category, embedding)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT DO NOTHING;
    """, (title, body, category, embedding))

supa_conn.commit()
print("Migration complete!")

# Check
supa_cur.execute("SELECT COUNT(*) FROM documents;")
count = supa_cur.fetchone()[0]
print(f"Documents in Supabase: {count}")

local_conn.close()
supa_conn.close()