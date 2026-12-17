# finetuning/prepare_dataset.py
"""
Prepare the fine-tuning dataset

Builds question → answer pairs
from the documents stored in pgvector.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import psycopg2
from dotenv import load_dotenv

load_dotenv()

conn = psycopg2.connect(
    host=os.getenv("DB_HOST"),
    port=os.getenv("DB_PORT"),
    dbname=os.getenv("DB_NAME"),
    user=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
)
cur = conn.cursor()

# ── Hand-written question/answer pairs ────────────────────────
# High-quality data is what matters most for fine-tuning
# In practice, write around 100–1000 examples by hand
TRAINING_DATA = [
    {
        "instruction": "What is the F1 score? Explain briefly.",
        "input": "",
        "output": "The F1 score is the harmonic mean of Precision and Recall."
                  " computed as F1 = 2 × Precision × Recall ÷ (Precision + Recall)."
                  " It is especially useful when classes are imbalanced.",
    },
    {
        "instruction": "Show me code that runs cross-validation with scikit-learn.",
        "input": "",
        "output": "from sklearn.model_selection import cross_val_score\n"
                  "from sklearn.ensemble import RandomForestClassifier\n\n"
                  "model = RandomForestClassifier()\n"
                  "scores = cross_val_score(model, X, y, cv=5, scoring='f1')\n"
                  "print(f'F1 score: {scores.mean():.3f} ± {scores.std():.3f}')",
    },
    {
        "instruction": "What are the main ways to handle missing values in Pandas?",
        "input": "",
        "output": "There are three main approaches.\n"
                  "1. Drop: df.dropna() removes rows that contain missing values\n"
                  "2. Fill: df.fillna(value) replaces them with a specific value (mean, median, etc.)\n"
                  "3. Interpolate: df.interpolate() fills them from neighboring values\n"
                  "Mean imputation for numeric columns and mode imputation for categorical columns are common.",
    },
    {
        "instruction": "Give three ways to reduce AWS EC2 costs.",
        "input": "",
        "output": "1. Use spot instances: up to 90% cheaper than on-demand."
                  " Ideal for interruptible batch jobs.\n"
                  "2. Reserved instances: up to 75% off with a 1–3 year commitment.\n"
                  "3. Delete unused resources: regularly remove unused EBS volumes, EIPs and snapshots.",
    },
    {
        "instruction": "What is a Kubernetes Pod?",
        "input": "",
        "output": "A Pod is the smallest deployable unit in Kubernetes.\n"
                  "It is a group of one or more containers that run on the same node\n"
                  "and share storage, network and runtime specifications.\n"
                  "It is defined in a YAML manifest file.",
    },
    # Add more data (100+ examples recommended in practice)
    {
        "instruction": "Explain the difference between Precision and Recall in machine learning.",
        "input": "",
        "output": "Precision: the share of predicted positives that were actually positive."
                  " Calculated as TP / (TP + FP). Prioritize it when you want fewer false positives.\n"
                  "Recall: the share of actual positives that were correctly detected."
                  " Calculated as TP / (TP + FN). Prioritize it when you want fewer missed cases.",
    },
    {
        "instruction": "How do I select specific columns from a Pandas DataFrame?",
        "input": "",
        "output": "There are several ways to select columns.\n"
                  "Single column: df['column_name'] or df.column_name\n"
                  "Multiple columns: df[['column1', 'column2']]\n"
                  "Conditional: df.loc[condition, 'column_name'] or df.iloc[row_index, column_index]",
    },
    {
        "instruction": "Explain the difference between AWS S3 and EBS.",
        "input": "",
        "output": "S3 (Simple Storage Service): object storage."
                  " Files are managed by key. Scalable and cheap. Suited to static files and backups.\n"
                  "EBS (Elastic Block Store): block storage."
                  " An HDD/SSD attached to an EC2 instance."
                  " Used for databases, OS disks and similar.",
    },
]


def save_dataset(data: list[dict], output_file: str):
    """Save the dataset in JSONL format"""
    # Split into training (80%) and validation (20%)
    split_idx = int(len(data) * 0.8)
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    # Save as a JSONL file
    train_file = output_file.replace(".jsonl", "_train.jsonl")
    val_file = output_file.replace(".jsonl", "_val.jsonl")

    with open(train_file, "w", encoding="utf-8") as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(val_file, "w", encoding="utf-8") as f:
        for item in val_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Training data: {len(train_data)} examples → {train_file}")
    print(f"Validation data: {len(val_data)} examples → {val_file}")
    return train_file, val_file


def format_prompt(item: dict) -> str:
    """Convert to the Alpaca format"""
    if item["input"]:
        return (
            f"### Instruction:\n{item['instruction']}\n\n"
            f"### Input:\n{item['input']}\n\n"
            f"### Response:\n{item['output']}"
        )
    return (
        f"### Instruction:\n{item['instruction']}\n\n"
        f"### Response:\n{item['output']}"
    )


if __name__ == "__main__":
    os.makedirs("finetuning", exist_ok=True)

    print(f"Dataset size: {len(TRAINING_DATA)}")
    print("\n--- Sample ---")
    print(format_prompt(TRAINING_DATA[0]))

    train_file, val_file = save_dataset(
        TRAINING_DATA,
        "finetuning/dataset.jsonl"
    )
    print("\nDataset ready")