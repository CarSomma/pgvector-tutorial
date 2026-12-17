# 03_ingest.py
import psycopg2
from google import genai
from google.genai import types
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

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"), http_options={"api_version": "v1"})

def get_embedding(text: str) -> list[float]:
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=768,
        ),
    )
    return result.embeddings[0].values

def insert_document(title: str, body: str, category: str) -> int:
    """Store a document together with its embedding"""
    # Concatenate title and body and generate the embedding
    text_to_embed = f"{title}\n\n{body}"
    embedding = get_embedding(text_to_embed)

    cur.execute("""
        INSERT INTO documents (title, body, category, embedding)
        VALUES (%s, %s, %s, %s)
        RETURNING id;
    """, (title, body, category, embedding))

    doc_id = cur.fetchone()[0]
    conn.commit()
    return doc_id


# Insert sample documents
sample_docs = [
    {
        "title": "Evaluation metrics for machine learning models",
        "body": "Explains evaluation metrics such as accuracy, recall and the F1 score."
                " For classification problems, each metric is computed from the confusion matrix."
                " The F1 score is the harmonic mean of Precision and Recall,"
                " computed as F1 = 2 × Precision × Recall ÷ (Precision + Recall).",
        "category": "ML",
    },
    {
        "title": "Model evaluation with scikit-learn",
        "body": "How to evaluate models with Python's scikit-learn library."
                " Explains how to use cross_val_score and classification_report.",
        "category": "ML",
    },
    {
        "title": "Data preprocessing with Pandas",
        "body": "Explains how to handle missing values, type conversion and outliers."
                " Covers basic DataFrame operations and cleaning steps.",
        "category": "Python",
    },
    {
        "title": "AWS cost optimization in practice",
        "body": "Introduces cost reduction techniques: choosing EC2 instance types, using spot instances,"
                " and deleting unused resources.",
        "category": "Cloud",
    },
    {
        "title": "Kubernetes Pod basics",
        "body": "Explains the concept of the Pod, the smallest deployable unit in Kubernetes,"
                " and how to write manifest definitions in YAML.",
        "category": "Cloud",
    },
]

for doc in sample_docs:
    doc_id = insert_document(doc["title"], doc["body"], doc["category"])
    print(f"Stored: id={doc_id} / {doc['title']}")