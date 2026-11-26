"""
Interactive Academic Web Visualization Package for ACD-MMKTv3 and pyKT Baselines.

Provides:
- Configuration and dataset path isolation (Eedi Task 3 & 4 and XES3G5M).
- Complete question, solution, Knowledge Concept, and letterboxed visual metadata stores.
- Offline local Ollama (qwen2.5:7b) Chinese-to-English math translation service with SQLite cache.
- Exact Fold-0 live trajectory inference and 4-tier evidence extraction engine.
- FastAPI backend serving the interactive academic research web interface.
"""

__all__ = [
    "config",
    "question_store",
    "translator",
    "inference_engine",
    "server",
]
