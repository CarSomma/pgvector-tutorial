# evals/dataset.py

# Evaluation dataset
# Each entry consists of "question, expected answer elements, expected retrieved documents"
EVAL_DATASET = [
    {
        "id": "eval_001",
        "question": "How is the F1 score calculated?",
        "expected_answer_keywords": ["Precision", "Recall", "harmonic mean", "2"],
        "expected_docs": ["Evaluation metrics for machine learning models"],
        "category": "ML",
    },
    {
        "id": "eval_002",
        "question": "How do I evaluate a model with scikit-learn?",
        "expected_answer_keywords": ["cross_val_score", "classification_report", "scikit-learn"],
        "expected_docs": ["Model evaluation with scikit-learn"],
        "category": "ML",
    },
    {
        "id": "eval_003",
        "question": "How can I lower AWS costs?",
        "expected_answer_keywords": ["EC2", "spot instance", "cost"],
        "expected_docs": ["AWS cost optimization in practice"],
        "category": "Cloud",
    },
    {
        "id": "eval_004",
        "question": "How do I handle missing values in Pandas?",
        "expected_answer_keywords": ["missing values", "DataFrame", "Pandas"],
        "expected_docs": ["Data preprocessing with Pandas"],
        "category": "Python",
    },
    {
        "id": "eval_005",
        "question": "How do I write a Kubernetes manifest file?",
        "expected_answer_keywords": ["YAML", "Pod", "Kubernetes"],
        "expected_docs": ["Kubernetes Pod basics"],
        "category": "Cloud",
    },
    {
        "id": "eval_006",
        "question": "Which metric balances a model's precision and recall?",  # ← does not literally say "F1 score"
        "expected_answer_keywords": ["F1", "Precision", "Recall"],
        "expected_docs": ["Evaluation metrics for machine learning models"],
        "category": "ML",
    },
    {
        "id": "eval_007",
        "question": "How do I cross-validate a machine learning model in Python?",
        "expected_answer_keywords": ["cross_val_score", "scikit-learn"],
        "expected_docs": ["Model evaluation with scikit-learn"],
        "category": "ML",
    },
]