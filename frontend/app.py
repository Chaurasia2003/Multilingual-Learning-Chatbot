# frontend/app.py
import streamlit as st
from pathlib import Path
import tempfile
import os
from api_client import API

st.set_page_config(page_title="Multilingual Learning Chatbot", layout="wide")
st.title("🌏 Multilingual Learning & Translation Chatbot")

with st.sidebar:
    st.header("Backend Settings")
    base_url = st.text_input("FastAPI Base URL", value="http://localhost:8000")
    api = API(base_url)
    if st.button("Check Health"):
        try:
            res = api.health()
            st.success(f"OK — {res}")
        except Exception as e:
            st.error(f"Health check failed: {e}")

    st.markdown("---")
    st.subheader("LLM Preference")
    prefer = st.radio("Choose model", options=["qwen", "oss120"], index=0, horizontal=True)
    st.markdown("---")
    st.caption("Upload supports: txt, pdf, docx, png, jpg, jpeg, webp, tif, tiff, bmp")

# Tabs
upload_tab, type_tab, chat_tab = st.tabs(["📤 Upload Files", "⌨️ Type Text", "💬 Chat / Learn"])

with upload_tab:
    st.subheader("Upload a file in any Indian language")
    lang_hint = st.text_input("Language hint (Tesseract codes, e.g., hin+eng or auto)", value="auto")
    f = st.file_uploader("Choose a file", type=["txt", "pdf", "docx", "png", "jpg", "jpeg", "webp", "tif", "tiff", "bmp"])
    if st.button("Process Upload", use_container_width=True):
        if not f:
            st.warning("Please upload a file first.")
        else:
            # write to a temp file and call backend
            tmp = tempfile.NamedTemporaryFile(delete=False)
            try:
                content = f.read()
                tmp.write(content)
                tmp.flush()
                tmp.close()
                with st.spinner("Processing (OCR → Translate → Embed → Store)…"):
                    try:
                        res = api.upload(tmp.name, lang_hint=lang_hint)
                        st.success(f"Uploaded. doc_id={res.get('doc_id')}")
                        export_path = res.get("export_path")
                        if export_path:
                            st.info(f"Export scheduled at backend path: {export_path}")
                        # show download link (if backend reachable)
                        doc_id = res.get("doc_id")
                        if doc_id:
                            st.markdown(f"[Download exported .txt]({api.download_export_url(doc_id)})")
                    except Exception as e:
                        st.error(f"Upload failed: {e}")
            finally:
                try:
                    os.unlink(tmp.name)
                except Exception:
                    pass

with type_tab:
    st.subheader("Paste or type text in any Indian language")
    lang_hint2 = st.text_input("Language hint", value="auto", key="lang2")
    text = st.text_area("Your text", height=200)
    if st.button("Ingest Text", use_container_width=True):
        if not text.strip():
            st.warning("Please type something.")
        else:
            with st.spinner("Translating → Embedding → Storing…"):
                try:
                    res = api.ingest_text(text, lang_hint=lang_hint2)
                    st.success(f"Ingested. doc_id={res.get('doc_id')}")
                    if res.get("export_path"):
                        st.info(f"Export will be at {res['export_path']}")
                        st.markdown(f"[Download exported .txt]({api.download_export_url(res['doc_id'])})")
                except Exception as e:
                    st.error(f"Ingest failed: {e}")

with chat_tab:
    st.subheader("Ask questions, translate, or get corrections/explanations")
    mode = st.radio("Mode", options=["answer", "translate", "explain"], index=0, horizontal=True)
    target_lang = st.text_input("Answer/translation language", value="English")
    query = st.text_area("Your prompt / question / text", height=160)
    if st.button("Send", use_container_width=True):
        if not query.strip():
            st.warning("Please enter a query.")
        else:
            with st.spinner("Thinking…"):
                try:
                    ans = api.chat(query, target_lang=target_lang, prefer=prefer, mode=mode)
                    st.markdown("### Response")
                    st.write(ans)
                except Exception as e:
                    st.error(f"Chat failed: {e}")

st.caption("Tip: Use ‘translate’ mode to convert arbitrary text to a target language; ‘explain’ mode for language learning feedback.")
