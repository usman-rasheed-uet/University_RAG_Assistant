# Riverside University RAG Assistant

An end-to-end Retrieval-Augmented Generation (RAG) application that answers questions based on trusted university policy documents, provides traceable citations, and enforces Role-Based Access Control (RBAC).

## Setup Instructions
1. Clone the repo: `git clone https://github.com/your-username/riverside-rag-assistant.git`
2. Create virtual environment: `python -m venv .venv`
3. Activate: `.\.venv\Scripts\activate` (Windows) or `source .venv/bin/activate` (Mac/Linux)
4. Install dependencies: `pip install -r requirements.txt`
5. Copy `.env.example` to `.env` and add your Azure API keys.
6. Run the notebooks in order (01 to 06) to process data and build the index.
7. Start the API: `uvicorn api:app --reload`
8. Start the UI: `streamlit run streamlit_app.py`

## Architecture & Features
- **Data**: 27 synthetic documents across 5 categories (PDF, MD, CSV).
- **Chunking**: Config A (300/50) selected based on Hit@3 and MRR@3 metrics.
- **Retrieval**: Dense (Chroma), Keyword (BM25), and Hybrid (RRF).
- **Security**: Server-side RBAC (student/staff/examiner) and Prompt Injection defense.
- **Evaluation**: 60-question dataset measuring accuracy, abstention, and citation validity.