# RAG Document Assistant

A production-style Retrieval-Augmented Generation (RAG) system that allows user to upload any PDF document and ask natural language questions about it. Built from scratch without using high-level frameworks like LangChain.

---

## What It Does

Upload any PDF — a technical manual, policy document, research paper, or report — and ask questions about it in plain English. The system finds the most relevant sections from the document and either generates a grounded answer using an LLM or shows you the exact source text directly.

---

## How It Works

The pipeline has five stages:

**1. Parsing** — the uploaded PDF is read page by page using `pdfplumber`. Raw text is extracted, cleaned of formatting noise, and split into meaningful chunks based on the document's section structure.

**2. Embedding** — each chunk is converted into a 384-dimensional vector using the `all-MiniLM-L6-v2` sentence transformer model from HuggingFace. These vectors capture the semantic meaning of each chunk.

**3. Indexing** — the vectors are stored in a local ChromaDB vector database along with the original text and metadata. The index is rebuilt automatically every time a new document is uploaded.

**4. Hybrid Retrieval** — when a question is asked, it is first rewritten by the LLM into richer search terms. The rewritten query is then passed to two search methods in parallel: vector search (semantic similarity via ChromaDB) and keyword search (word overlap scoring). Results from both are combined using Reciprocal Rank Fusion (RRF) to produce the final top-3 chunks.

**5. Generation** — the retrieved chunks are passed to the Groq LLM (Llama 3.3 70B) as context alongside the original question. The LLM generates a grounded answer using only the provided context, preventing hallucination.

---

## Project Structure

```
RAG/
├── app.py                          # Streamlit web application — run this
├── src/
│   └── parser.py                   # PDF parsing, cleaning, and chunking functions
├── notebooks/
│   ├── 2_pdf_parsing.ipynb      # 2 parsing and chunking exploration
│   ├── 3_embeddings_vectorstore.ipynb  # 3 embeddings and ChromaDB
│   ├── 4_retriever_generator.ipynb     # 4 — retriever and LLM connection
│   └── 5_hybrid_search.ipynb    # 5 — query rewriting and hybrid search
├── data/
│   ├── chroma_db/                  # ChromaDB persistent storage (auto-created)
│   └── uploaded_temp.pdf           # temporary file for uploaded PDFs (auto-created)
├── requirements.txt
└── README.md
```

---

## Tech Stack

| Component | Tool |
|---|---|
| PDF Parsing | `pdfplumber` |
| Text Embeddings | `sentence-transformers` — `all-MiniLM-L6-v2` |
| Vector Store | `ChromaDB` (local, persistent) |
| Keyword Search | Custom word overlap scoring (no extra library) |
| Result Fusion | Reciprocal Rank Fusion (RRF) |
| LLM | Groq API — `llama-3.3-70b-versatile` (free) |
| Web UI | `Streamlit` |

---

## Setup

**1. Clone the repository**
```bash
git clone https://github.com/username/RAG.git
cd RAG
```

**2. Create and activate a virtual environment**
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Add your Groq API key**

Get a free key at https://console.groq.com and paste it into `app.py`:
```python
GROQ_API_KEY = "api_key"
```

**5. Run the app**
```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

---

## Usage

1. Upload any PDF using the file uploader
2. Wait for the success message confirming the document has been indexed
3. Type a question in the chat input at the bottom
4. Choose between **Generated answer** (LLM synthesizes the answer) or **Exact source chunks** (shows the raw text from the document directly)

---

## Notebooks

The `notebooks/` folder contains a exploration of each component. Each notebook is self-contained and builds on the previous day's work. They are intended as learning material and documentation of the development process — the actual production code lives in `src/parser.py` and `app.py`.

| Notebook | What it covers |
|---|---|
| `2_pdf_parsing.ipynb` | PDF extraction with pdfplumber, text cleaning, structure-aware chunking |
| `3_embeddings_vectorstore.ipynb` | Sentence transformer embeddings, ChromaDB setup, similarity search |
| `4_retriever_generator.ipynb` | Retriever function, prompt engineering, LLM integration, full pipeline |
| `5_hybrid_search.ipynb` | Query rewriting, keyword search, RRF fusion, comparison with Day 4 |

---

## Requirements

```
pdfplumber
sentence-transformers
chromadb
groq
streamlit
```

