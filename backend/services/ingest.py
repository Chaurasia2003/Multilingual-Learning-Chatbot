from pathlib import Path
from typing import List, Dict, Tuple
from docx import Document

from .ocr import ocr_images_from_pdf, ocr_from_image_path
from utils.file_utils import ext_of


def extract_text_any(path: Path, lang_hint: str = "") -> str:
    ext = ext_of(path)
    if ext == "txt":
        return path.read_text(encoding="utf-8", errors="ignore")
    if ext == "pdf":
        return ocr_images_from_pdf(path, lang_hint)
    if ext in {"png", "jpg", "jpeg", "webp", "tif", "tiff", "bmp"}:
        return ocr_from_image_path(path, lang_hint)
    if ext == "docx":
        doc = Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs)
    raise ValueError(f"Unsupported extension: {ext}")


def simple_sentence_chunk(text: str, max_chars: int = 800) -> List[str]:
    parts: List[str] = []
    buf = []
    total = 0

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if total + len(line) + 1 > max_chars:
            parts.append(" ".join(buf))
            buf = [line]
            total = len(line)
        else:
            buf.append(line)
            total += len(line) + 1

    if buf:
        parts.append(" ".join(buf))
    return parts
