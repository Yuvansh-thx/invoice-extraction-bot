import json
import os
import re

import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pypdf import PdfReader

INVOICE_FIELDS = [
    "Invoice no.",
    "Description",
    "Quantity",
    "Date",
    "Unit price",
    "Amount",
    "Total",
    "Email",
    "Phone number",
    "Address",
]


def get_pdf_text(pdf_source) -> str:
    """Extract readable text from an invoice PDF file."""
    reader = PdfReader(pdf_source)
    return "\n".join((page.extract_text() or "").strip() for page in reader.pages if page.extract_text())


def build_llm(provider: str, model_name: str, temperature: float, base_url: str, api_key: str = ""):
    """Instantiate the selected LangChain chat model."""
    if provider == "Ollama (Local / Remote)":
        return ChatOllama(model=model_name, temperature=temperature, base_url=base_url)
    return ChatOpenAI(model=model_name, temperature=temperature, api_key=api_key, base_url=base_url or None)


def _parse_invoice_json(raw_text: str) -> dict:
    """Safely extract a JSON object of invoice fields from model output."""
    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if not match:
        return {}
    candidate = match.group(0)
    try:
        data = json.loads(candidate)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def extract_invoice_fields(pages_text: str, llm) -> dict:
    """Ask the LLM to extract structured invoice fields as clean JSON."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Extract invoice metadata from the text below and return ONLY a single valid JSON object "
                "with these exact keys (use empty string \"\" if missing):\n"
                "\"Invoice no.\", \"Description\", \"Quantity\", \"Date\", \"Unit price\", "
                "\"Amount\", \"Total\", \"Email\", \"Phone number\", \"Address\".\n"
                "Do not wrap in markdown fences or add any explanation.",
            ),
            ("human", "Invoice Text:\n{pages}"),
        ]
    )
    raw = (prompt | llm | StrOutputParser()).invoke({"pages": pages_text[:6000]})
    parsed = _parse_invoice_json(raw)
    return {field: str(parsed.get(field, "")).strip() for field in INVOICE_FIELDS}


def process_invoices(pdf_sources: list, llm) -> pd.DataFrame:
    """Extract structured rows from a list of invoice PDFs into a DataFrame."""
    rows: list[dict] = []
    for src in pdf_sources:
        name = getattr(src, "name", None) or os.path.basename(str(src))
        raw_text = get_pdf_text(src)
        record = extract_invoice_fields(raw_text, llm) if raw_text else {f: "" for f in INVOICE_FIELDS}
        record["Source File"] = name
        rows.append(record)

    cols = ["Source File", *INVOICE_FIELDS]
    return pd.DataFrame(rows, columns=cols)
