from typing import Literal
from models.clients import qwen_client, oss120_client


SYSTEM_TRANSLATE = (
    "You are a professional translator for Indian languages. "
    "Always preserve meaning, names, numbers, and formatting when possible."
)


def translate_text(
    text: str,
    target_lang: str = "English",
    prefer: Literal["qwen", "oss120"] = "qwen",
) -> str:
    client = qwen_client if prefer == "qwen" else oss120_client
    messages = [
        {"role": "system", "content": SYSTEM_TRANSLATE},
        {
            "role": "user",
            "content": f"Translate the text below into {target_lang}.\n\n{text}",
        },
    ]
    return client.chat(messages, temperature=0.1, max_tokens=2048)


def explain_and_correct(
    text: str,
    target_lang: str = "English",
    prefer: Literal["qwen", "oss120"] = "qwen",
) -> str:
    client = qwen_client if prefer == "qwen" else oss120_client
    messages = [
        {
            "role": "system",
            "content": (
                "You are a patient language tutor. Explain grammar, vocabulary, and style. "
                "Provide corrections with reasons, then a clean improved version."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Please analyze the following text written by a learner.\n"
                f"1) Point out mistakes.\n2) Explain them in {target_lang}.\n"
                f"3) Provide an improved version in {target_lang}.\n\nTEXT:\n{text}"
            ),
        },
    ]
    return client.chat(messages, temperature=0.2, max_tokens=2048)
