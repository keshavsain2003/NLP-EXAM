"""Central settings for the whole project (paths and default parameters)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
TEXT_DIR = DATA_DIR / "text"
STRUCTURED_DIR = DATA_DIR / "structured"
PROCESSED_DIR = DATA_DIR / "processed"
UPLOAD_DIR = DATA_DIR / "uploads"

SOURCES_CSV = DATA_DIR / "sources.csv"
METADATA_CSV = DATA_DIR / "metadata.csv"

DOCS_FILE = PROCESSED_DIR / "documents.jsonl"
CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"
RELATIONS_FILE = PROCESSED_DIR / "relations.csv"
DUPLICATES_FILE = PROCESSED_DIR / "duplicates.csv"
DOC_CLASSIFIER_FILE = PROCESSED_DIR / "doc_type_classifier.joblib"

# Chunking. First choice was 120 words (MiniLM reads at most ~256 word-pieces, about 180 English words).
# Part G (Notebook 06) measured 80 / 120 / 200 words: 200 gave the best adaptive retrieval
# (MRR 0.830 vs 0.759 for 120), because facts stay together with their context ("for non-EU students ...").
# Final setting chosen from that measurement:
CHUNK_WORDS = 200
CHUNK_OVERLAP_SENTENCES = 1

# Two chunks with TF-IDF cosine >= this value count as near-duplicates.
NEAR_DUPLICATE_THRESHOLD = 0.85

# The year the data was collected (used when a document mentions no year at all).
COLLECTION_YEAR = 2026
