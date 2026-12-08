from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

PDF_PATH = BASE_DIR / "aapl-20230930.pdf"

CHROMA_PATH = BASE_DIR / "chroma_db"

COLLECTION_NAME = "apple_annual_report"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

TOP_K = 3

VECTOR_WEIGHT = 0.5
BM25_WEIGHT = 0.5