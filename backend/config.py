import os
from pathlib import Path


# --- Core paths ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
EXPORTS_DIR = DATA_DIR / "exports"
UPLOADS_DIR = DATA_DIR / "uploads"
for d in (DATA_DIR, EXPORTS_DIR, UPLOADS_DIR):
    d.mkdir(parents=True, exist_ok=True)


# --- Milvus ---
MILVUS_HOST = os.getenv("MILVUS_HOST", "111.118.189.124")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
MILVUS_DB = os.getenv("MILVUS_DB", "default")
COLLECTION = os.getenv("MILVUS_COLLECTION", "multilingual_docs")
VECTOR_DIM = int(os.getenv("VECTOR_DIM", "768")) # match your embedding model


# --- Models served on GPU ---
# Assume OpenAI-compatible endpoints (vLLM or similar). Adjust if needed.
QWEN_BASE_URL = os.getenv("QWEN_BASE_URL", "http://111.118.189.124:8100/v1")
GPT120_BASE_URL = os.getenv("GPT120_BASE_URL", "http://111.118.189.124:11435/api/generate")
EMBED_BASE_URL = os.getenv("EMBED_BASE_URL", "http://111.118.189.124:8050")


QWEN_MODEL = os.getenv("QWEN_MODEL", "/home/expadmin/Mayank/Qwen")
GPT120_MODEL = os.getenv("GPT120_MODEL", "gpt-oss:120b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L12-v2")


# --- App ---
MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", "50"))
ALLOWED_EXTS = {"txt","pdf","png","jpg","jpeg","webp","tif","tiff","bmp","docx"}
DEFAULT_SOURCE_LANG = os.getenv("DEFAULT_SOURCE_LANG", "auto")


# --- Security / CORS ---
CORS_ALLOW_ORIGINS = os.getenv("CORS_ALLOW_ORIGINS", "*").split(",")
API_KEY = os.getenv("API_KEY", "change-me")