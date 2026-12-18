BEGIN;

/* Enable pgvector */
CREATE EXTENSION IF NOT EXISTS vector;


/* =========================================
   SECURITY ROLES
   ========================================= */

REVOKE CREATE ON SCHEMA public FROM PUBLIC;

CREATE ROLE rag_reader
    NOLOGIN
    NOSUPERUSER
    NOBYPASSRLS;

CREATE ROLE rag_ingestor
    NOLOGIN
    NOSUPERUSER
    NOBYPASSRLS;


/* =========================================
   DOCUMENTS TABLE
   ========================================= */

CREATE TABLE documents (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id   TEXT NOT NULL CHECK (length(tenant_id) > 0),
    title       TEXT NOT NULL,
    body        TEXT NOT NULL,
    category    TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);


/* =========================================
   CHUNKS TABLE
   ========================================= */

CREATE TABLE chunks (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id BIGINT NOT NULL,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    body        TEXT NOT NULL,
    embedding   VECTOR(1024) NOT NULL,

    FOREIGN KEY (document_id)
        REFERENCES documents(id)
        ON DELETE CASCADE,

    UNIQUE (document_id, chunk_index)
);


/* =========================================
   INDEXES
   ========================================= */

/* B-tree index for tenant filtering */
CREATE INDEX documents_tenant_idx
    ON documents (tenant_id);

/* HNSW index for semantic similarity search */
CREATE INDEX chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops)
     WITH (
        m = 16,              -- max connections per node (accuracy vs. memory trade-off)
        ef_construction = 64 -- search width during build (higher = more accurate, slower build)
    );

/* =========================================
   ROW-LEVEL SECURITY
   ========================================= */

ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents FORCE ROW LEVEL SECURITY;

ALTER TABLE chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE chunks FORCE ROW LEVEL SECURITY;


/* =========================================
   READER SECURITY POLICIES
   ========================================= */

/* Readers can only access their own documents */
CREATE POLICY reader_documents
    ON documents
    FOR SELECT
    TO rag_reader
    USING (
        tenant_id = current_user::text
    );

/* Readers can only access chunks belonging
   to documents they are authorized to read */
CREATE POLICY reader_chunks
    ON chunks
    FOR SELECT
    TO rag_reader
    USING (
        EXISTS (
            SELECT 1
            FROM documents AS d
            WHERE d.id = chunks.document_id
        )
    );


/* =========================================
   INGESTION SECURITY POLICIES
   ========================================= */

/* Trusted ingestion role can read documents */
CREATE POLICY ingestor_documents_select
    ON documents
    FOR SELECT
    TO rag_ingestor
    USING (true);

/* Trusted ingestion role can insert documents */
CREATE POLICY ingestor_documents_insert
    ON documents
    FOR INSERT
    TO rag_ingestor
    WITH CHECK (true);

/* Trusted ingestion role can insert chunks
   associated with existing documents */
CREATE POLICY ingestor_chunks_insert
    ON chunks
    FOR INSERT
    TO rag_ingestor
    WITH CHECK (
        EXISTS (
            SELECT 1
            FROM documents AS d
            WHERE d.id = chunks.document_id
        )
    );


/* =========================================
   DATABASE PRIVILEGES
   ========================================= */

/* Remove public access */
REVOKE ALL ON documents, chunks FROM PUBLIC;

/* Allow roles to access the schema */
GRANT USAGE ON SCHEMA public
    TO rag_reader, rag_ingestor;

/* Agent receives read-only access */
GRANT SELECT ON documents, chunks
    TO rag_reader;

/* Ingestion service receives insert access */
GRANT SELECT, INSERT ON documents
    TO rag_ingestor;

GRANT INSERT ON chunks
    TO rag_ingestor;

/* Allow ingestion to generate primary keys */
GRANT USAGE ON SEQUENCE
    documents_id_seq,
    chunks_id_seq
    TO rag_ingestor;

COMMIT;