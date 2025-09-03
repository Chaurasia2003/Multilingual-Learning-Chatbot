# backend/services/milvus_client.py
import logging
from typing import List, Dict
from pymilvus import (
    connections,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection,
    utility,
)
from config import MILVUS_HOST, MILVUS_PORT, COLLECTION, VECTOR_DIM
from models.clients import embed_client

logger = logging.getLogger("milvus_client")
logger.setLevel(logging.INFO)


def connect():
    """
    Ensure connection to Milvus.
    """
    try:
        connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT)
    except Exception as e:
        logger.exception("Failed to connect to Milvus: %s", e)
        raise


def ensure_collection() -> Collection:
    """
    Create the collection if it doesn't exist and return Collection object.
    """
    connect()
    if not utility.has_collection(COLLECTION):
        logger.info("Creating Milvus collection: %s", COLLECTION)
        fields = [
            FieldSchema(name="pk", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=128),
            FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="lang", dtype=DataType.VARCHAR, max_length=16),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=8192),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=VECTOR_DIM),
        ]
        schema = CollectionSchema(fields, description="Multilingual document chunks")
        col = Collection(name=COLLECTION, schema=schema)

        # create index on embedding
        try:
            col.create_index(
                field_name="embedding",
                index_params={"index_type": "IVF_FLAT", "metric_type": "IP", "params": {"nlist": 1024}},
            )
            logger.info("Created index on %s.embedding", COLLECTION)
        except Exception:
            logger.exception("Failed to create index (it might already exist).")

        # load into memory for search
        try:
            col.load()
        except Exception:
            logger.exception("Failed to load collection into memory.")
    else:
        col = Collection(COLLECTION)
    return col


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Ask the embedding model for embeddings.
    """
    if not texts:
        return []
    try:
        vecs = embed_client.embed(texts)
        if not isinstance(vecs, list):
            raise ValueError("Embedding model returned unexpected response")
        return vecs
    except Exception as e:
        logger.exception("Embedding failed: %s", e)
        raise


def insert_chunks(doc_id: str, lang: str, chunks: List[str]) -> None:
    """
    Insert a list of text chunks into Milvus under the provided doc_id.
    """
    if not chunks:
        return
    col = ensure_collection()
    vecs = embed_texts(chunks)
    if len(vecs) != len(chunks):
        logger.warning("Number of embeddings (%d) != number of chunks (%d)", len(vecs), len(chunks))
    count = len(chunks)
    # The schema places pk first (auto_id), so we pass None for pk values
    payload = [
        [None] * count,  # pk (auto id)
        [doc_id] * count,
        [str(i) for i in range(count)],
        [lang] * count,
        chunks,
        vecs,
    ]
    try:
        col.insert(payload)
        col.flush()
        logger.info("Inserted %d chunks for doc_id=%s", count, doc_id)
    except Exception:
        logger.exception("Failed to insert chunks into Milvus.")
        raise


def search_similar(query: str, top_k: int = 5) -> List[Dict]:
    """
    Return top_k similar chunks for the query. Each result dict contains:
    {doc_id, chunk_id, lang, text, score}
    """
    if not query:
        return []
    col = ensure_collection()
    qvec = embed_texts([query])[0]
    try:
        results = col.search(
            data=[qvec],
            anns_field="embedding",
            param={"metric_type": "IP", "params": {"nprobe": 16}},
            limit=top_k,
            output_fields=["doc_id", "chunk_id", "lang", "text"],
        )
    except Exception:
        logger.exception("Milvus search failed.")
        return []

    hits = results[0] if results else []
    out = []
    for h in hits:
        # h.entity stores the row data
        try:
            row = {
                "doc_id": h.entity.get("doc_id"),
                "chunk_id": h.entity.get("chunk_id"),
                "lang": h.entity.get("lang"),
                "text": h.entity.get("text"),
                "score": float(h.distance) if hasattr(h, "distance") else None,
            }
        except Exception:
            logger.exception("Failed to parse hit entity.")
            continue
        out.append(row)
    return out
