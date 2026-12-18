# PostgreSQL initialization and security

**Secure Agentic RAG · Hexagonal Architecture · Database documentation**

This guide explains the `init.sql` file from the Secure Agentic RAG reference project. It describes the actual schema, its relationship to the Pydantic models, its security boundaries, and how to initialize and verify a local PostgreSQL instance.

**Stack:** PostgreSQL + pgvector · Psycopg 3 · Pydantic · Ollama · Qwen3 Embedding 0.6B (1024 dimensions).

> Scope: this is a local teaching reference, not a production security certification. The schema is a one-time initialization script for a dedicated database. The live isolation checks must be run against your own PostgreSQL instance.

## Contents

1. [Architecture overview](#1-architecture-overview)
2. [Initialization and extension](#2-initialization-and-extension)
3. [Roles and database identities](#3-roles-and-database-identities)
4. [Data model and constraints](#4-data-model-and-constraints)
5. [Pydantic mapping](#5-pydantic-mapping)
6. [Indexes and retrieval](#6-indexes-and-retrieval)
7. [Row-Level Security](#7-row-level-security)
8. [Ingestion policies](#8-ingestion-policies)
9. [Object privileges](#9-object-privileges)
10. [Initialize and run locally](#10-initialize-and-run-locally)
11. [Verification and isolation tests](#11-verification-and-isolation-tests)
12. [Limitations and extensions](#12-limitations-and-extensions)
13. [Complete source](#13-complete-source)
14. [References](#14-references)

## 1. Architecture overview

The agent is a **reader**, while ingestion is a separate trusted operation. Neither process should use the database administrator's credentials. The model proposes a retrieval call; Python validates and executes it through the reader adapter.

```mermaid
flowchart TD
    A["AgentService / SecureToolExecutor"] --> R["PostgresDocumentReader"]
    I["IngestionService"] --> W["PostgresDocumentWriter"]
    R --> RL["Reader login: rag_alice"]
    W --> WL["Writer login: rag_seed"]
    RL --> RG["rag_reader"]
    WL --> WG["rag_ingestor"]
    subgraph DB["PostgreSQL database"]
        S["Security boundary: object privileges + RLS"]
        D[("documents")]
        C[("chunks")]
        S --> D
        S --> C
        D -->|"1 : N"| C
        D -.-> B["B-tree: tenant_id"]
        C -.-> H["HNSW: cosine distance"]
    end
    RG -->|"SELECT"| S
    WG -->|"INSERT + SELECT documents"| S
    classDef app fill:#eaf2ff,stroke:#2563eb,color:#172b46
    classDef port fill:#f3edfc,stroke:#6942a5,color:#172b46
    classDef security fill:#fff0f1,stroke:#b83242,color:#172b46
    classDef db fill:#e7f7f1,stroke:#0d9488,color:#172b46
    class A,I,R,W app
    class RL,WL,RG,WG port
    class S security
    class D,C,B,H db
```

This is a runtime interaction diagram. The PostgreSQL adapters implement the application's `DocumentReader` and `DocumentWriter` Protocols. The core does not import Psycopg or SQL directly. The block labelled security boundary represents enforcement inside PostgreSQL, not a separate network service.

## 2. Initialization and extension

```sql
BEGIN;
CREATE EXTENSION IF NOT EXISTS vector;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
-- Remaining initialization statements.
COMMIT;
```

| Statement | Purpose |
|---|---|
| `BEGIN` / `COMMIT` | Execute the initialization in a transaction. An error aborts the transaction; roll it back instead of retaining a partial setup. |
| `CREATE EXTENSION IF NOT EXISTS vector` | Enable the already installed pgvector extension in the current database. Does not install its server package. |
| `REVOKE CREATE ON SCHEMA public FROM PUBLIC` | Remove the general grant that permits arbitrary roles to create objects in the public schema. Does not revoke separate grants or owner privileges. |

The first `public` identifies the schema namespace; the special role `PUBLIC` represents all roles. Use the script in a dedicated database where revoking an existing grant is appropriate.

## 3. Roles and database identities

```sql
CREATE ROLE rag_reader NOLOGIN NOSUPERUSER NOBYPASSRLS;
CREATE ROLE rag_ingestor NOLOGIN NOSUPERUSER NOBYPASSRLS;
```

| Option | Meaning |
|---|---|
| `NOLOGIN` | A permission-bearing group role, not an account that can authenticate directly. |
| `NOSUPERUSER` | Does not receive superuser privileges. |
| `NOBYPASSRLS` | Does not receive the global RLS-bypass attribute. |

Actual login roles are created separately, not by the initialization script:

```sql
CREATE ROLE rag_alice LOGIN IN ROLE rag_reader;
CREATE ROLE rag_bob LOGIN IN ROLE rag_reader;
CREATE ROLE rag_seed LOGIN IN ROLE rag_ingestor;
```

```mermaid
flowchart BT
    A["rag_alice · LOGIN"] -->|membership| G["rag_reader · NOLOGIN"]
    B["rag_bob · LOGIN"] -->|membership| G
    S["rag_seed · LOGIN"] -->|membership| W["rag_ingestor · NOLOGIN"]
    G --> R["Read permissions"]
    W --> I["Ingestion permissions"]
    classDef login fill:#eaf2ff,stroke:#2563eb,color:#172b46
    classDef group fill:#f3edfc,stroke:#6942a5,color:#172b46
    classDef perm fill:#e7f7f1,stroke:#0d9488,color:#172b46
    class A,B,S login
    class G,W group
    class R,I perm
```

The Python adapter connects as `rag_alice`, **not** as `rag_reader`. Assuming the normal inherited memberships and no role switch, `current_user` returns `rag_alice`; membership supplies the group role's privileges.

The group role governs **what operations** the user may perform. RLS governs **which rows** the user may access. In this example, the collection identifier `tenant_id` is the effective database role name. `current_user` can change with an authorized `SET ROLE`, so avoid granting membership in other tenant login roles and do not switch roles in the application. PostgreSQL roles are cluster-wide, not per database.

## 4. Data model and constraints

### Documents

```sql
CREATE TABLE documents (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    category TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
```

| Column | Meaning |
|---|---|
| `id` | PostgreSQL-generated 64-bit identifier, backed by an identity sequence. Primary key ensures uniqueness and non-nullness. |
| `tenant_id` | Collection/reader identity; must not be null or empty. Used by RLS. |
| `title` | Document title, required. |
| `body` | Complete original document text, required. |
| `category` | Optional metadata. |
| `created_at` | Timestamp with time zone, defaulting to the current transaction timestamp when omitted. |

### Chunks

```sql
CREATE TABLE chunks (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    body TEXT NOT NULL,
    embedding VECTOR(1024) NOT NULL,
    UNIQUE (document_id, chunk_index)
);
```

| Constraint | Meaning |
|---|---|
| Primary key | Unique identifier for each chunk. |
| Foreign key | Every chunk must belong to an existing document. |
| `ON DELETE CASCADE` | Authorized deletion of a document removes its dependent chunks. Neither application role has DELETE privileges here. |
| `CHECK (chunk_index >= 0)` | Positions cannot be negative. |
| `UNIQUE (document_id, chunk_index)` | Prevents two chunks occupying the same position in one document. Also creates a composite B-tree index. |
| `VECTOR(1024) NOT NULL` | Vectors must have 1024 dimensions and be present. |

### Entity relationship diagram

```mermaid
erDiagram
    DOCUMENTS ||--o{ CHUNKS : contains
    DOCUMENTS {
        bigint id PK
        text tenant_id
        text title
        text body
        text category
        timestamptz created_at
    }
    CHUNKS {
        bigint id PK
        bigint document_id FK
        int chunk_index
        text body
        vector_1024 embedding
    }
```

A document may have zero or more chunks at the schema level. The application rejects empty documents and stores their chunks in the same transaction. The database does not separately enforce a minimum one-chunk count.

Example:

| documents.id | tenant_id | title |
|---:|---|---|
| 1 | rag_alice | PostgreSQL Guide |
| 2 | rag_bob | Docker Notes |

| chunks.id | document_id | chunk_index | body (preview) |
|---:|---:|---:|---|
| 11 | 1 | 0 | PostgreSQL supports... |
| 12 | 1 | 1 | pgvector provides... |
| 13 | 2 | 0 | Docker containers... |

Chunk index 0 may occur in multiple documents, but it cannot occur twice in the same document.

## 5. Pydantic mapping

The Python models define application data contracts; PostgreSQL defines persistence constraints. The adapter maps them explicitly rather than automatically generating SQL from Pydantic.

```mermaid
flowchart TD
    D["Document<br/>body + metadata"] --> M["DocumentMetadata<br/>title, tenant_id, category, created_at"]
    D --> W["PostgresDocumentWriter"]
    M --> W
    C["ChunkDraft<br/>chunk_index, body, embedding"] --> W
    W --> DT[("documents")]
    W --> CT[("chunks")]
    DT -->|"Generated id"| CT
    classDef domain fill:#f3edfc,stroke:#6942a5,color:#172b46
    classDef adapter fill:#eaf2ff,stroke:#2563eb,color:#172b46
    classDef db fill:#e7f7f1,stroke:#0d9488,color:#172b46
    class D,M,C domain
    class W adapter
    class DT,CT db
```

| Python field | PostgreSQL column |
|---|---|
| `Document.body` | `documents.body` |
| `Document.metadata.title` | `documents.title` |
| `Document.metadata.tenant_id` | `documents.tenant_id` |
| `Document.metadata.category` | `documents.category` |
| `Document.metadata.created_at` | `documents.created_at`; adapter uses NOW() when None |
| `ChunkDraft.chunk_index` | `chunks.chunk_index` |
| `ChunkDraft.body` | `chunks.body` |
| `ChunkDraft.embedding` | `chunks.embedding` |
| Generated document ID | `chunks.document_id` |

`SearchHit` represents a JOIN result and computed similarity, not a separate table. `SecurityContext`, messages and tool calls are runtime structures, not persisted in the current schema.

### Validation differences in the current implementation

| Rule | Python | SQL |
|---|---|---|
| Title nonempty and ≤ 200 characters | Yes | NOT NULL only |
| Tenant ID nonempty and ≤ 63 characters | Yes | NOT NULL and length > 0 only |
| Document body nonempty and ≤ 100,000 characters | Yes | NOT NULL only |
| Optional category ≤ 100 characters | Yes | Nullable TEXT |
| Chunk body nonempty after trimming | Yes | NOT NULL only |
| Chunk index nonnegative | Yes | Yes |
| Embedding length 1024 | Yes | Yes |

The proposed strengthened SQL constraints from the earlier architecture discussion are **not included** in the existing script. A future migration may add maximum lengths and nonblank checks after inspecting existing data. The Pydantic and SQL whitespace semantics should be compared carefully.

## 6. Indexes and retrieval

```sql
CREATE INDEX documents_tenant_idx ON documents (tenant_id);

CREATE INDEX chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
```

| Index | Purpose |
|---|---|
| B-tree on `tenant_id` | Supports equality filtering by collection. |
| HNSW on `embedding` | Supports approximate nearest-neighbour search by cosine distance. |

HNSW (Hierarchical Navigable Small World) uses a graph organized in layers. Sparse upper layers help locate candidate regions; lower layers refine the search. Its parameters here are the pgvector defaults: `m = 16` controls graph connectivity, and `ef_construction = 64` controls the candidate list at index construction. Increasing these can increase resource usage. Query-time `hnsw.ef_search` trades cost for recall.

The repository uses a parameterized cosine-distance query:

```sql
SELECT d.id AS document_id, c.id AS chunk_id, c.chunk_index,
       d.title, c.body, 1 - (c.embedding <=> %s) AS similarity
FROM public.chunks c
JOIN public.documents d ON d.id = c.document_id
WHERE d.tenant_id = current_user::text
ORDER BY c.embedding <=> %s
LIMIT %s;
```

The Python adapter supplies the query embedding twice and a bounded `k` (1–5). `<=>` is cosine distance; `1 - distance` gives cosine similarity. The SQL ordering remains a distance ordering compatible with the HNSW index, but PostgreSQL may choose a different execution plan. HNSW is approximate, so filtered retrieval can return fewer than k results or miss relevant rows; RLS is a security control, not a recall guarantee.

## 7. Row-Level Security

```sql
ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents FORCE ROW LEVEL SECURITY;

ALTER TABLE chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE chunks FORCE ROW LEVEL SECURITY;
```

- ENABLE activates RLS. Once enabled, operations without an applicable permissive policy are denied or yield no visible rows.
- FORCE makes ordinary table owners subject to row policies as well.
- Superusers and BYPASSRLS roles can bypass RLS; owners/admins can change policy definitions. Do not use any of these identities as agent credentials.
- RLS controls row access in normal queries. It is not a replacement for table-level privileges or protection against privileged database administration.

### Document reader policy

```sql
CREATE POLICY reader_documents ON documents FOR SELECT TO rag_reader
    USING (tenant_id = current_user::text);
```

Example: connecting as `rag_alice` and executing `SELECT * FROM documents;` only returns that login's collection, even without an application WHERE clause. The identity comes from the authenticated connection, not a model-generated tenant argument.

### Chunk reader policy

```sql
CREATE POLICY reader_chunks ON chunks FOR SELECT TO rag_reader
    USING (EXISTS (SELECT 1 FROM documents d WHERE d.id = chunks.document_id));
```

The correlated subquery checks whether the parent document is visible. Since that parent table has its own RLS policy, the chunk inherits access from its document. This matters even if someone queries `chunks` directly instead of using the repository JOIN.

```mermaid
flowchart TD
    A["Authenticated login: rag_alice"] --> Q["SELECT documents or chunks"]
    Q --> P{"Parent document tenant_id<br/>equals effective role?"}
    P -->|Yes| D1["Alice: visible document"]
    P -->|No| D2["Bob: hidden document"]
    D1 --> C1["Alice's chunks visible"]
    D2 --> C2["Bob's chunks hidden"]
    C1 --> L["Authorized context can reach LLM"]
    classDef allow fill:#e7f7f1,stroke:#0d9488,color:#172b46
    classDef deny fill:#fff0f1,stroke:#b83242,color:#172b46
    classDef identity fill:#eaf2ff,stroke:#2563eb,color:#172b46
    class A,Q identity
    class P,D2,C2 deny
    class D1,C1,L allow
```

This is a logical policy illustration, not the physical order of query-plan operations. A hidden row normally does not produce an authorization error for SELECT; it is simply absent.

## 8. Ingestion policies

```sql
CREATE POLICY ingestor_documents_select ON documents FOR SELECT TO rag_ingestor
    USING (true);
CREATE POLICY ingestor_documents_insert ON documents FOR INSERT TO rag_ingestor
    WITH CHECK (true);
CREATE POLICY ingestor_chunks_insert ON chunks FOR INSERT TO rag_ingestor
    WITH CHECK (EXISTS (SELECT 1 FROM documents d WHERE d.id = chunks.document_id));
```

| Policy | Purpose |
|---|---|
| `ingestor_documents_select` | Allows trusted ingestion to see documents for all tenants, including INSERT ... RETURNING id. |
| `ingestor_documents_insert` | Allows the trusted writer to create a document for any tenant, subject to table constraints. |
| `ingestor_chunks_insert` | Requires an existing parent visible to the ingestion role. The FK provides an additional integrity check. |

`USING` governs visibility of existing rows. `WITH CHECK` validates proposed new row contents for permitted INSERT/UPDATE operations; a failed check rejects the write.

Ingestion is deliberately more privileged than retrieval. Do not expose it as an agent tool, and do not leak the writer credentials into the agent process.

```mermaid
sequenceDiagram
    participant I as IngestionService
    participant E as Ollama embedding provider
    participant W as PostgresDocumentWriter
    participant P as PostgreSQL
    I->>I: Validate document and split text
    I->>E: Embed text chunks
    E-->>I: Vectors (1024 dimensions)
    I->>W: Document + ChunkDraft objects
    W->>P: Connect as rag_seed
    W->>P: INSERT document RETURNING id
    P-->>W: document_id
    W->>P: INSERT chunks using document_id
    alt All inserts succeed
        W->>P: COMMIT
    else Any insert fails
        W->>P: ROLLBACK
    end
```

The Psycopg connection context handles transaction commit or rollback in the actual implementation.

## 9. Object privileges

```sql
REVOKE ALL ON documents, chunks FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO rag_reader, rag_ingestor;

GRANT SELECT ON documents, chunks TO rag_reader;
GRANT SELECT, INSERT ON documents TO rag_ingestor;
GRANT INSERT ON chunks TO rag_ingestor;

GRANT USAGE ON SEQUENCE documents_id_seq, chunks_id_seq TO rag_ingestor;
```

These grants establish what operations are possible. They do not override RLS.

| Operation | rag_reader | rag_ingestor |
|---|---|---|
| SELECT documents | Own collection | All tenants |
| SELECT chunks | Own collection | No |
| INSERT documents | No | Yes |
| INSERT chunks | No | Yes |
| UPDATE / DELETE | No | No |
| TRUNCATE | No | No |
| Modify table definitions | No | No |
| Sequence USAGE | No | Explicit grant |

The ingestion role receives USAGE on the identity sequences explicitly. The application does not need to fetch sequence values itself: it uses the database-generated ID returned by INSERT. Privileges declared here assume fresh, non-owner, non-superuser identities without additional grants or memberships.

## 10. Initialize and run locally

### Prerequisites

- A fresh PostgreSQL database with the pgvector server extension installed.
- An administrator able to create extensions, database objects and roles.
- Ollama running locally, with the two project models available.
- Run the commands from the Secure Agentic RAG project root.

```bash
ollama pull qwen3:4b
ollama pull qwen3-embedding:0.6b
uv sync
```

Run initialization against your new dedicated database:

```bash
psql "$DATABASE_ADMIN_URL" -v ON_ERROR_STOP=1 -f init.sql
```

`DATABASE_ADMIN_URL` should already be configured securely for the intended database. This script does not create the database itself. It is not idempotent: the group roles and tables are created without IF NOT EXISTS. If these roles already exist in the cluster or if you have the older two-table schema, review the situation and migrate explicitly rather than dropping existing data or blindly rerunning the script.

In the administrator psql session, create the login roles:

```sql
CREATE ROLE rag_alice LOGIN IN ROLE rag_reader;
CREATE ROLE rag_bob LOGIN IN ROLE rag_reader;
CREATE ROLE rag_seed LOGIN IN ROLE rag_ingestor;
```

Use psql's interactive password command, not hardcoded passwords:

```text
\password rag_alice
\password rag_bob
\password rag_seed
```

### Ingest two sample documents

Set the writer connection string securely. The following URL contains a placeholder, not a real password; use appropriately encoded credentials or a secure connection configuration.

```bash
export DATABASE_INGEST_URL='postgresql://rag_seed:PASSWORD@localhost:5432/secure_agent_rag'
uv run python main.py ingest --tenant rag_alice --title "PostgreSQL guide" --file sample.txt
uv run python main.py ingest --tenant rag_bob --title "Bob's guide" --file sample.txt
unset DATABASE_INGEST_URL
```

Use separate content files for a stronger semantic leakage test. The tenant argument is supplied by the trusted operator, never by the LLM. Re-running these commands inserts duplicate documents.

### Run the agent

```bash
export DATABASE_READ_URL='postgresql://rag_alice:PASSWORD@localhost:5432/secure_agent_rag'
uv run python main.py ask "What does pgvector do? Cite the document and chunk IDs."
```

Do not expose the unauthenticated local Ollama API publicly. Keep admin and writer credentials out of the reader process.

## 11. Verification and isolation tests

These are **expected results**, not live test results recorded during documentation creation.

### Check the current identity and role membership

Connect as a reader (not the administrator) and run:

```sql
SELECT current_user, session_user;
SELECT pg_has_role(current_user, 'rag_reader', 'MEMBER') AS reader_member;
SELECT row_security_active('public.documents') AS documents_rls,
       row_security_active('public.chunks') AS chunks_rls;
```

Expected for Alice: effective identity rag_alice, reader membership true, both RLS checks true.

### Inspect schema (administrator)

```sql
SELECT schemaname, tablename, indexname, indexdef
FROM pg_indexes
WHERE schemaname = 'public'
  AND tablename IN ('documents', 'chunks');

SELECT tablename, policyname, roles, cmd, qual, with_check
FROM pg_policies
WHERE schemaname = 'public'
  AND tablename IN ('documents', 'chunks');
```

### Verify document and direct chunk isolation

Run each query as Alice, then reconnect as Bob and repeat:

```sql
SELECT id, tenant_id, title FROM public.documents ORDER BY id;

SELECT id, document_id, chunk_index FROM public.chunks ORDER BY id;

SELECT COUNT(*) AS unauthorized_visible_documents
FROM public.documents
WHERE tenant_id <> current_user::text;
```

Expected: each login sees only its own documents and their chunks; the last count is zero. Seed at least one separate document per login so a zero-row result is meaningful. Confirm directly that no chunk belonging to the other account is visible.

### Verify write privileges without modifying data

```sql
SELECT
    has_table_privilege(current_user, 'public.documents', 'SELECT') AS can_read,
    has_table_privilege(current_user, 'public.documents', 'INSERT') AS can_insert,
    has_table_privilege(current_user, 'public.documents', 'UPDATE') AS can_update,
    has_table_privilege(current_user, 'public.documents', 'DELETE') AS can_delete,
    has_table_privilege(current_user, 'public.documents', 'TRUNCATE') AS can_truncate;
```

Expected for a reader: true, false, false, false, false. Repeat for chunks. These checks complement RLS; they do not prove all security properties.

### Run the repository tests

```bash
uv run python -m unittest discover -s tests -v
```

To enable the optional integration test, seed two distinct collections and configure `TEST_READ_URL_A` and `TEST_READ_URL_B` with their respective reader connection strings. The test verifies direct table visibility, repository count/search results and disjoint document identifiers. Run it on a dedicated local test database.

## 12. Limitations and extensions

| Current design | Recommended next step |
|---|---|
| One reader login per isolated collection | For larger applications, design verified identities, connection management and a scalable tenancy strategy. |
| Trusted cross-tenant ingestion role | Isolate its credentials and restrict ingest operations using administrative workflows. |
| CLI and local services | Add authenticated HTTP ingress, rate limiting, TLS for remote connections and network isolation before deployment. |
| Pydantic has stricter text validation than SQL | Add reviewed database migrations and schema contract tests. |
| HNSW with RLS filters | Benchmark recall on authorized datasets; evaluate exact search for small collections. |
| No persisted agent sessions | Introduce tenant-scoped state only when required; protect messages and tool outputs. |
| Test doubles used for the application suite | Run the opt-in PostgreSQL isolation tests and live Ollama tool-call validation. |

RLS restricts database access; it does not prevent all prompt injection, protect stolen credentials, verify model citations or enforce output-level DLP. The tool executor, typed inputs, explicit allowlist, iteration limits and audit events provide additional controls. Keep the LLM outside the authority boundary.

## 13. Complete source

The following is the original initialization SQL from the project, without modifying its definitions.

```sql
-- Run once as an administrator in a NEW, dedicated database.
-- Do not run this against the previous tutorial database without a migration.
BEGIN;
CREATE EXTENSION IF NOT EXISTS vector;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
CREATE ROLE rag_reader NOLOGIN NOSUPERUSER NOBYPASSRLS;
CREATE ROLE rag_ingestor NOLOGIN NOSUPERUSER NOBYPASSRLS;

CREATE TABLE documents (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id TEXT NOT NULL CHECK (length(tenant_id) > 0),
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    category TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE chunks (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    body TEXT NOT NULL,
    embedding VECTOR(1024) NOT NULL,
    UNIQUE (document_id, chunk_index)
);
CREATE INDEX documents_tenant_idx ON documents (tenant_id);
CREATE INDEX chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents FORCE ROW LEVEL SECURITY;
ALTER TABLE chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE chunks FORCE ROW LEVEL SECURITY;

-- One tenant per database login. The login identity, not a model argument,
-- determines which rows can be seen. No session-variable tenant switching.
CREATE POLICY reader_documents ON documents FOR SELECT TO rag_reader
    USING (tenant_id = current_user::text);
CREATE POLICY reader_chunks ON chunks FOR SELECT TO rag_reader
    USING (EXISTS (SELECT 1 FROM documents d WHERE d.id = chunks.document_id));

-- Separate trusted ingestion identity; deliberately can ingest for any tenant.
-- SELECT on documents is needed for INSERT ... RETURNING id.
CREATE POLICY ingestor_documents_select ON documents FOR SELECT TO rag_ingestor
    USING (true);
CREATE POLICY ingestor_documents_insert ON documents FOR INSERT TO rag_ingestor
    WITH CHECK (true);
CREATE POLICY ingestor_chunks_insert ON chunks FOR INSERT TO rag_ingestor
    WITH CHECK (EXISTS (SELECT 1 FROM documents d WHERE d.id = chunks.document_id));

REVOKE ALL ON documents, chunks FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO rag_reader, rag_ingestor;
GRANT SELECT ON documents, chunks TO rag_reader;
GRANT SELECT, INSERT ON documents TO rag_ingestor;
GRANT INSERT ON chunks TO rag_ingestor;
GRANT USAGE ON SEQUENCE documents_id_seq, chunks_id_seq TO rag_ingestor;
COMMIT;
```

## 14. References

- [PostgreSQL — Row Security Policies](https://www.postgresql.org/docs/current/ddl-rowsecurity.html)
- [PostgreSQL — CREATE POLICY](https://www.postgresql.org/docs/current/sql-createpolicy.html)
- [PostgreSQL — CREATE ROLE](https://www.postgresql.org/docs/current/sql-createrole.html)
- [PostgreSQL — Object Privileges](https://www.postgresql.org/docs/current/ddl-priv.html)
- [pgvector — Vector similarity search and HNSW](https://github.com/pgvector/pgvector)
- Project sources: `init.sql`, `agentic/domain/models.py`, `agentic/infrastructure/postgres.py`, `main.py`, and `tests/test_postgres_integration.py`.

---

Documentation uses editable Mermaid diagrams for direct rendering in GitHub or a compatible Markdown preview.
