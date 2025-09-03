from typing import List, Tuple
from pathlib import Path
from PIL import Image
import pytesseract
from pdf2image import convert_from_path


# Return text extracted from image/pdf using OCR
def _ocr_image(img: Image.Image, lang_hint: str = "") -> str:
    # lang_hint like "hin+eng"; leave empty to let Tesseract auto-detect if configured
    config = "--psm 6"
    return pytesseract.image_to_string(img, lang=lang_hint or None, config=config)


def ocr_images_from_pdf(pdf_path: Path, lang_hint: str = "") -> str:
    pages = convert_from_path(str(pdf_path))
    texts: List[str] = []
    for page in pages:
        texts.append(_ocr_image(page, lang_hint))
    return "\n".join(texts)


def ocr_from_image_path(path: Path, lang_hint: str = "") -> str:
    img = Image.open(path)
    return _ocr_image(img, lang_hint)
