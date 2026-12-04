import glob
import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from utils import build_llm, process_invoices

load_dotenv()

LOCAL_MODELS = ["qwen2.5:1.5b", "llama3.2:1b"]
CLOUD_PRESETS = {
    "Groq (Free tier available)": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.1-8b-instant",
        "suggested_models": ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"],
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "suggested_models": ["gpt-4o-mini", "gpt-4o"],
    },
    "Google Gemini (OpenAI endpoint)": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-2.0-flash",
        "suggested_models": ["gemini-2.0-flash", "gemini-2.5-flash"],
    },
    "Custom OpenAI-Compatible": {"base_url": "", "default_model": "", "suggested_models": []},
}


def get_setting(key: str, default: str = "") -> str:
    env_val = os.getenv(key)
    if env_val:
        return env_val
    try:
        secret_val = st.secrets.get(key)
        if secret_val:
            return str(secret_val)
    except Exception:
        pass
    return default


@st.cache_data(ttl=120, show_spinner=False)
def fetch_cloud_models(api_key: str, base_url: str) -> list[str]:
    client = OpenAI(api_key=api_key, base_url=base_url or None)
    return sorted(m.id for m in client.models.list().data if getattr(m, "id", None))


st.set_page_config(page_title="Invoice Extraction Bot", page_icon="🧾", layout="wide")
st.title("🧾 Invoice Extraction Bot")
st.caption("Upload PDF invoices (or use the included samples) to extract structured line-item and billing fields into a CSV table.")

default_provider = get_setting("LLM_PROVIDER", "Ollama (Local / Remote)")
provider_options = ["Ollama (Local / Remote)", "Cloud API (OpenAI-Compatible)"]
provider_index = provider_options.index(default_provider) if default_provider in provider_options else 0

with st.sidebar:
    st.subheader("Model Settings")
    provider = st.radio("Provider", provider_options, index=provider_index)
    api_key = ""
    if provider == "Ollama (Local / Remote)":
        default_model = get_setting("OLLAMA_MODEL", "qwen2.5:1.5b")
        idx = LOCAL_MODELS.index(default_model) if default_model in LOCAL_MODELS else 0
        selected_model = st.selectbox("Ollama Model", LOCAL_MODELS, index=idx)
        custom_model = st.text_input("Or custom Ollama model", value="")
        model_name = custom_model.strip() or selected_model
        base_url = st.text_input("Ollama Base URL", value=get_setting("OLLAMA_BASE_URL", "http://localhost:11434"))
    else:
        preset_name = st.selectbox("Cloud Provider Preset", list(CLOUD_PRESETS.keys()))
        preset = CLOUD_PRESETS[preset_name]
        base_url = st.text_input(
            "API Base URL",
            value=get_setting("OPENAI_BASE_URL", "") or preset["base_url"],
            key=f"base_url_{preset_name}",
        )
        api_key = st.text_input("API Key", value=get_setting("OPENAI_API_KEY", ""), type="password")
        available_models = list(preset["suggested_models"])
        if api_key.strip():
            try:
                live = fetch_cloud_models(api_key.strip(), base_url.strip())
                if live:
                    available_models = live
            except Exception:
                pass
        default_cloud = get_setting("CLOUD_MODEL", "") or preset["default_model"]
        if available_models:
            idx = available_models.index(default_cloud) if default_cloud in available_models else 0
            selected_cloud = st.selectbox("Model", available_models, index=idx, key=f"sel_{preset_name}")
            custom_cloud = st.text_input("Or custom model ID", value="", key=f"cust_{preset_name}")
            model_name = custom_cloud.strip() or selected_cloud
        else:
            model_name = st.text_input("Model Name", value=default_cloud, key=f"mod_{preset_name}")

    st.divider()
    st.subheader("Invoices Source")
    uploaded_pdfs = st.file_uploader("Upload Invoice PDFs", type=["pdf"], accept_multiple_files=True)
    sample_invoices = sorted(glob.glob("Invoice/*.pdf"))
    use_sample = st.checkbox(f"Use built-in sample invoices ({len(sample_invoices)} PDFs)", value=not bool(uploaded_pdfs))

if st.button("Extract Invoice Data", type="primary", use_container_width=True):
    sources = uploaded_pdfs if uploaded_pdfs else (sample_invoices if use_sample else [])
    if not sources:
        st.warning("Upload at least one invoice PDF or enable the sample invoices.")
    elif provider != "Ollama (Local / Remote)" and not api_key.strip():
        st.warning("Please enter an API key in the sidebar or Secrets.")
    else:
        try:
            llm = build_llm(provider, model_name.strip(), 0.0, base_url.strip(), api_key.strip())
            with st.spinner(f"Extracting fields from {len(sources)} invoice(s) using {model_name}..."):
                df = process_invoices(sources, llm)
            st.success(f"Extracted structured data from {len(df)} invoice(s)!")
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Download Extracted Invoices CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="extracted_invoices.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Invoice extraction failed: {exc}")
