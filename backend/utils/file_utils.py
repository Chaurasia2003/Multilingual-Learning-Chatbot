# backend/utils/file_utils.py
import hashlib
from pathlib import Path
from typing import Tuple
from uuid import uuid4
import os

from config import UPLOADS_DIR

# ensure upload dir exists
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


def save_upload(filename: str, content: bytes) -> Path:
    """
    Save an uploaded file into UPLOADS_DIR, prefix with a UUID to avoid collisions.
    Returns the saved Path.
    """
    safe_name = Path(filename).name  # drop any path components
    unique = f"{uuid4().hex}_{safe_name}"
    path = UPLOADS_DIR / unique
    path.write_bytes(content)
    return path


def ext_of(pathlike) -> str:
    """
    Return file extension (without dot, lowercase) for a Path or filename.
    """
    p = Path(pathlike)
    return p.suffix.lower().lstrip(".")


def make_doc_id(path: Path) -> str:
    """
    Create a small stable doc id based on file name + first 2KB of content.
    """
    h = hashlib.sha1()
    h.update(path.name.encode("utf-8", errors="ignore"))
    try:
        chunk = path.read_bytes()[:2048]
        h.update(chunk)
    except Exception:
        # fallback to name-only hash
        pass
    return h.hexdigest()[:16]
