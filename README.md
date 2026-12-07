# Energy Trading Load Forecasting & TPA Regulatory AI Assistant (PoC)

**Live Demo:** https://pea-etp-tpa-platform-megaloverz.streamlit.app/

A personal proof-of-concept (PoC) web application demonstrating how applied AI and API-driven forecasting can support Thailand’s transition toward Third Party Access (TPA) and Direct PPA energy markets.

## Business Problem
1. **Imbalance Risk in Energy Trading:** Under Thailand’s TPA framework, deviations between scheduled and actual 15-minute/hourly power delivery incur Imbalance Charges. Grid analysts and market participants need fast, API-accessible load forecasting integrated into trading workflows.
2. **Dense Regulatory Lookups:** Navigating Thailand’s draft Third Party Access (TPA) Code across connection, wheeling, and imbalance clauses manually is slow and prone to misinterpretation.

## Key Features
* **Smart Load Forecasting (API-Driven):** Sends recent hourly AMR meter load profiles to a decoupled FastAPI inference backend deployed on Render, returning next-hour demand predictions, delta metrics, API latency, and interactive Plotly visualizations.
* **TPA Code AI Assistant (RAG):** Uses a multilingual sentence-transformer (`paraphrase-multilingual-MiniLM-L12-v2`) with a FAISS vector store and Maximal Marginal Relevance (MMR) retrieval to answer complex Thai TPA regulatory queries with exact clause references and expandable source PDF chunks.

## System Architecture

```mermaid
flowchart LR
    User["User / Energy Analyst"] --> UI["Streamlit App<br/>(Streamlit Cloud)"]
    UI -->|"POST /api/v1/forecast<br/>(X-API-Key)"| API["FastAPI ML Service<br/>(Render)"]
    API -->|"Next-Hour Forecast + Latency"| UI
    UI -->|"MMR Retrieval (k=8, fetch_k=20)"| DB[("FAISS Vector Index<br/>ERC Draft TPA Code")]
    DB -->|"Top Relevant Clauses"| LLM["Gemini LLM<br/>(LangChain RAG)"]
    LLM -->|"Clause-Cited Answer"| UI
```

## Tech Stack
* **Frontend & Visualization:** Python, Streamlit, Plotly, Pandas
* **ML Inference Backend:** FastAPI, Scikit-learn, Render ([Backend Repo](https://github.com/MegaLoverz/energy-trading-api))
* **RAG & LLM Pipeline:** LangChain, Google Gemini API, FAISS, HuggingFace Embeddings

## Note on Data & Governance
This is an independent personal prototype built strictly with publicly available regulatory hearing documents (Thailand’s ERC Draft TPA Code) and synthetic AMR meter load profiles. No proprietary or confidential utility data is used.