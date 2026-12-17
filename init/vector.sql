/* 
 * Initialize pgvector extension and create documents table
 */
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    content TEXT,
    embedding VECTOR(1024)
);

/* Create index for embedding column */
CREATE INDEX IF NOT EXISTS documents_embedding_idx
    ON documents USING hnsw (embedding vector_cosine_ops);
    /* WITH (m = 16, ef_construction = 64); */