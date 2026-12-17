/* 
 * Initialize pgvector extension and create documents table
 */
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id          SERIAL PRIMARY KEY,
    title       TEXT NOT NULL,
    body        TEXT NOT NULL,
    category    TEXT,
    created_at  TIMESTAMP DEFAULT NOW(),
    embedding   Vector(1024)
);

/* Create index for embedding column */
CREATE INDEX IF NOT EXISTS documents_embedding_idx
    ON documents USING hnsw (embedding vector_cosine_ops);
    WITH (
        m = 16,              -- max connections per node (accuracy vs. memory trade-off)
        ef_construction = 64 -- search width during build (higher = more accurate, slower build)
    );