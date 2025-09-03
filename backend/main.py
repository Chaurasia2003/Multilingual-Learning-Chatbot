# backend/main.py
import logging
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, Literal
from pathlib import Path

from config import CORS_ALLOW_ORIGINS, MAX_FILE_MB, DEFAULT_SOURCE_LANG, EXPORTS_DIR, ALLOWED_EXTS
from utils.file_utils import save_upload, make_doc_id, ext_of
from services.ingest import extract_text_any, simple_sentence_chunk
from services.translate import translate_text, explain_and_correct
from services.milvus_client import insert_chunks
from services.qa import rag_answer
from services.tasks import export_to_txt_async

import os

logger = logging.getLogger("backend")
logging.basicConfig(level=logging.INFO)

EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Multilingual Learning Chatbot")
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOW_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatReq(BaseModel):
    query: str
    target_lang: str = "English"
    prefer: Literal["qwen", "oss120"] = "qwen"
    mode: Literal["answer", "translate", "explain"] = "answer"


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/upload")
async def upload(background: BackgroundTasks, file: UploadFile = File(...), lang_hint: Optional[str] = Form(DEFAULT_SOURCE_LANG)):
    """
    Upload a file (pdf, image, docx, txt...). OCR or extract, translate to English,
    save an export txt in background, chunk, embed and insert into Milvus.
    """
    raw = await file.read()
    size_mb = (len(raw) / (1024 * 1024))
    if size_mb > MAX_FILE_MB:
        raise HTTPException(status_code=413, detail=f"File too large: {size_mb:.1f} MB > {MAX_FILE_MB} MB")

    # Save upload
    saved = save_upload(file.filename, raw)
    ext = ext_of(saved)
    if ext not in ALLOWED_EXTS:
        # clean up
        try:
            saved.unlink(missing_ok=True)
        except Exception:
            pass
        raise HTTPException(status_code=400, detail=f"Unsupported extension: {ext}")

    doc_id = make_doc_id(saved)

    try:
        # 1) Extract text from whatever was uploaded
        src_text = extract_text_any(saved, lang_hint or "")
        if not src_text or not src_text.strip():
            logger.warning("No text extracted from %s", saved)
            english = ""
        else:
            # 2) Translate to English for normalized storage
            english = translate_text(src_text, target_lang="English", prefer="qwen")
    except Exception as e:
        logger.exception("Extraction/translation failed: %s", e)
        raise HTTPException(status_code=500, detail="Failed to extract/translate uploaded file")

    # 3) Export to txt in background
    out_path = export_to_txt_async(background, doc_id, english)

    # 4) Chunk, embed & insert in Milvus (store in English as canonical)
    try:
        chunks = simple_sentence_chunk(english, max_chars=800)
        insert_chunks(doc_id=doc_id, lang="en", chunks=chunks)
    except Exception:
        logger.exception("Failed to chunk/embed/insert, continuing (export succeeded).")

    return {"doc_id": doc_id, "export_path": str(out_path)}


@app.post("/ingest-text")
async def ingest_text(background: BackgroundTasks, text: str = Form(...), lang_hint: Optional[str] = Form(DEFAULT_SOURCE_LANG)):
    """
    Directly ingest text (user typed/pasted). Translate -> export background -> chunk+embed.
    """
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="Empty text")

    # create a pseudo path for id generation
    pseudo = Path(f"text-{abs(hash(text))}.txt")
    doc_id = make_doc_id(pseudo)

    try:
        english = translate_text(text, target_lang="English", prefer="qwen")
    except Exception:
        english = ""
        logger.exception("Translation of provided text failed.")

    out_path = export_to_txt_async(background, doc_id, english)

    try:
        chunks = simple_sentence_chunk(english, max_chars=800)
        insert_chunks(doc_id=doc_id, lang="en", chunks=chunks)
    except Exception:
        logger.exception("Chunk/embed/insert failed for typed text.")

    return {"doc_id": doc_id, "export_path": str(out_path)}


@app.get("/download/{doc_id}")
def download(doc_id: str):
    p = EXPORTS_DIR / f"{doc_id}.txt"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(str(p), filename=f"{doc_id}.txt")


@app.post("/chat")
def chat(req: ChatReq):
    """
    Modes:
      - translate: translate req.query -> req.target_lang
      - explain: analyze and correct (language learning)
      - answer: do RAG against uploaded docs and answer in target_lang
    """
    try:
        if req.mode == "translate":
            return {"answer": translate_text(req.query, target_lang=req.target_lang, prefer=req.prefer)}
        if req.mode == "explain":
            return {"answer": explain_and_correct(req.query, target_lang=req.target_lang, prefer=req.prefer)}
        # RAG
        ans = rag_answer(req.query, target_lang=req.target_lang, prefer=req.prefer)
        return {"answer": ans}
    except Exception:
        logger.exception("Chat endpoint error.")
        raise HTTPException(status_code=500, detail="Failed to process chat request")
