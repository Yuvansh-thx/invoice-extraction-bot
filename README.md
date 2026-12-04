# Invoice Extraction Bot (LangChain + PyPDF + Streamlit)

Extracts structured billing fields (`Invoice no.`, `Description`, `Quantity`, `Date`, `Unit price`, `Amount`, `Total`, `Email`, `Phone number`, `Address`) from PDF invoices into an interactive table and downloadable CSV.

## Features
- Built-in sample invoice PDFs (`Invoice/`) or batch PDF upload
- Safe JSON extraction (`json.loads`, replacing unsafe `eval`)
- Supports local **Ollama** and **Cloud APIs** (Groq, OpenAI, Gemini)

## Run Locally
```bash
ollama pull qwen2.5:1.5b
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
