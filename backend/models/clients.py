import os
import json
import base64
import requests
from typing import List, Optional

from config import (
    QWEN_BASE_URL,
    GPT120_BASE_URL,
    EMBED_BASE_URL,
    QWEN_MODEL,
    GPT120_MODEL,
    EMBED_MODEL,
)


class OpenAICompat:
    def __init__(self, base_url: str, model: str, api_key: Optional[str] = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.getenv("LLM_API_KEY", "none")

    def chat(
        self,
        messages: List[dict],
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ):
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        r = requests.post(url, headers=headers, json=payload, timeout=120)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()

    def embed(self, texts: List[str]):
        url = f"{self.base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.model, "input": texts}
        r = requests.post(url, headers=headers, json=payload, timeout=120)
        r.raise_for_status()
        data = r.json()["data"]
        return [row["embedding"] for row in data]


# --------- LLM Clients ---------
qwen_client = OpenAICompat(QWEN_BASE_URL, QWEN_MODEL)
oss120_client = OpenAICompat(GPT120_BASE_URL, GPT120_MODEL)

# --------- Embedding Client ---------
embed_client = OpenAICompat(EMBED_BASE_URL, EMBED_MODEL)
