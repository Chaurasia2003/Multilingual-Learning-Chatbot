# frontend/api_client.py
import requests
import os
from typing import Optional

class API:
    def __init__(self, base_url: str):
        self.base = base_url.rstrip("/")

    def health(self, timeout: int = 10):
        r = requests.get(f"{self.base}/health", timeout=timeout)
        r.raise_for_status()
        return r.json()

    def upload(self, file_path: str, lang_hint: str = "auto", timeout: int = 600):
        """
        Upload a local file path to the backend /upload.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(file_path)
        with open(file_path, "rb") as f:
            files = {"file": (os.path.basename(file_path), f)}
            data = {"lang_hint": lang_hint}
            r = requests.post(f"{self.base}/upload", files=files, data=data, timeout=timeout)
        r.raise_for_status()
        return r.json()

    def ingest_text(self, text: str, lang_hint: str = "auto", timeout: int = 120):
        data = {"text": text, "lang_hint": lang_hint}
        r = requests.post(f"{self.base}/ingest-text", data=data, timeout=timeout)
        r.raise_for_status()
        return r.json()

    def chat(self, query: str, target_lang: str = "English", prefer: str = "qwen", mode: str = "answer", timeout: int = 120):
        payload = {"query": query, "target_lang": target_lang, "prefer": prefer, "mode": mode}
        r = requests.post(f"{self.base}/chat", json=payload, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        # Support both {"answer": "..."} and raw string responses
        return data.get("answer") if isinstance(data, dict) and "answer" in data else data

    def download_export_url(self, doc_id: str) -> str:
        """
        Return a URL to download exported txt (backend must be reachable from the frontend runtime).
        """
        return f"{self.base}/download/{doc_id}"
