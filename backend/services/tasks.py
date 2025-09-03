# backend/services/tasks.py
from pathlib import Path
from fastapi import BackgroundTasks
from config import EXPORTS_DIR
import logging

logger = logging.getLogger("tasks")
logger.setLevel(logging.INFO)


def export_to_txt_async(background: BackgroundTasks, doc_id: str, english_text: str) -> Path:
    """
    Schedule a background write of an English text export and return the path.
    """
    out = EXPORTS_DIR / f"{doc_id}.txt"

    def _write():
        try:
            out.write_text(english_text, encoding="utf-8")
            logger.info("Wrote export %s", out)
        except Exception:
            logger.exception("Failed to write export file %s", out)

    background.add_task(_write)
    return out
