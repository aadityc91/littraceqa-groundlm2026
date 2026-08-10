"""Paths and constants for the LitTraceQA pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "data"
POOL_PATH = DATA / "paper_metadata.jsonl"
VALIDATION_PATH = DATA / "validation.jsonl"
VALIDATION_INPUTS_PATH = DATA / "validation_inputs.jsonl"
EVALUATOR = ROOT / "data" / "scripts" / "evaluate.py"

CACHE = ROOT / "cache"
RUNS = ROOT / "runs"

BM25_K1 = 1.5
BM25_B = 0.75

DENSE_MODEL = "Snowflake/snowflake-arctic-embed-m-v1.5"
DENSE_MODEL_KEY = "arctic_m"  # cache filename component
DENSE_BATCH_SIZE = 32

TOP_K = 100  # candidate depth kept per retriever per query
RRF_K = 60

# gold set sizes are near-deterministic by family (single: 1, multi: 4 in 27/29)
FAMILY_K = {"hidden_source_single_paper": 1, "multi_paper": 4}
