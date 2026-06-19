# 📊 FinRAG — Financial Retrieval-Augmented Generation

A production-ready RAG system for querying financial documents (PDFs, 10-Ks, earnings reports) using LLMs with cited answers.

---

## 🏗️ Architecture

```
PDF / TXT
   │
   ▼
[Ingester] ── chunk + embed ──► [Milvus Vector DB]
                                        │
User Query ──► [Embedder] ──► [Semantic Search] ──► Top-K chunks
                                        │
                               [Reranker (CrossEncoder)]
                                        │
                               Top-N chunks + context
                                        │
                               [LLM (OpenAI / Groq)]
                                        │
                               Answer + cited sources
```

---

## 📁 Project Structure

```
finrag/
├── app/
│   ├── api/
│   │   └── routes.py          # FastAPI endpoints
│   └── core/
│       ├── embedder.py        # Embedding model wrapper
│       ├── ingester.py        # PDF/TXT → chunks
│       ├── vector_store.py    # Milvus operations
│       ├── reranker.py        # Cross-encoder reranking
│       ├── llm.py             # LLM wrapper (OpenAI/Groq/Anthropic)
│       └── rag_pipeline.py    # Orchestrates the full pipeline
├── conf/
│   └── config.py              # Central config (loads .env)
├── docker/
│   └── docker-compose.yml     # Milvus + MinIO + Attu
├── frontend/
│   └── app.py                 # Streamlit chat UI
├── scripts/
│   ├── ingest_cli.py          # CLI ingestion tool
│   └── eval.py                # Retrieval evaluation (Hit Rate, MRR)
├── tests/
│   └── sample_qa.json         # Sample QA pairs for eval
├── data/
│   └── uploads/               # Uploaded files stored here
├── main.py                    # FastAPI app entry point
├── requirements.txt
└── .env_user                  # Copy this to .env and fill in your keys
```

---

## 🚀 Step-by-Step Setup

### Prerequisites
- Python 3.10+
- Docker Desktop (for Milvus)
- An API key from OpenAI, Groq (free), or Anthropic

---

### Step 1 — Clone / set up the project

```bash
# If you cloned from GitHub:
git clone https://github.com/YOUR_USERNAME/finrag.git
cd finrag

# Create and activate a virtual environment
python -m venv venv

# On macOS/Linux:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

---

### Step 2 — Configure environment variables

```bash
# Copy the template to .env
cp .env_user .env

# Open .env and fill in your API key
# Example for Groq (free tier — recommended for beginners):
#   LLM_PROVIDER=groq
#   GROQ_API_KEY=gsk_your_key_here
#   LLM_MODEL=llama3-8b-8192
```

Get a **free** Groq API key at: https://console.groq.com

---

### Step 3 — Install Python dependencies

```bash
pip install -r requirements.txt
```

> ⚠️ This installs PyTorch + transformers. It may take 3–5 minutes.
> If you have GPU support, install the CUDA version of torch separately.

---

### Step 4 — Start Milvus (vector database)

```bash
cd docker
docker-compose up -d
cd ..
```

Wait ~30 seconds, then verify it's running:
```bash
docker ps
# You should see: milvus-standalone, milvus-etcd, milvus-minio, milvus-attu
```

You can also open the Milvus web UI at: **http://localhost:3100**

---

### Step 5 — Start the API server

```bash
python main.py
```

You should see:
```
INFO:     Uvicorn running on http://0.0.0.0:8000
```

Open the interactive API docs at: **http://localhost:8000/docs**

---

### Step 6 — Ingest your first document

**Option A — via the API docs (easiest):**
1. Open http://localhost:8000/docs
2. Click `POST /api/v1/ingest` → "Try it out"
3. Upload a PDF (e.g. a company's annual report)
4. Click Execute

**Option B — via the CLI:**
```bash
python scripts/ingest_cli.py --file path/to/report.pdf

# Ingest an entire folder:
python scripts/ingest_cli.py --dir path/to/docs/
```

**Option C — via curl:**
```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -F "file=@path/to/report.pdf"
```

---

### Step 7 — Start the chat UI

Open a **new terminal** (keep main.py running):
```bash
streamlit run frontend/app.py
```

Open: **http://localhost:8501**

---

### Step 8 — Ask questions!

Try questions like:
- *"What was the total revenue for the year?"*
- *"What are the key risk factors mentioned?"*
- *"What was the net income compared to last year?"*

---

## 🧪 Running the Evaluation

Edit `tests/sample_qa.json` with questions relevant to your documents:

```json
[
  {
    "question": "What was the Q3 revenue?",
    "expected_source": "apple_10k_2023.pdf"
  }
]
```

Then run:
```bash
python scripts/eval.py --qa-file tests/sample_qa.json
```

You'll get output like:
```
📊 EVALUATION RESULTS
  Questions:  10
  Hit Rate:   80.0%   (8 hits, 2 misses)
  MRR:        0.7083
```

---

## ⚙️ Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai`, `groq`, or `anthropic` |
| `LLM_MODEL` | `gpt-4o-mini` | Model name for chosen provider |
| `CHUNK_SIZE` | `512` | Characters per chunk |
| `CHUNK_OVERLAP` | `64` | Overlap between chunks |
| `TOP_K_RETRIEVE` | `20` | Candidates fetched from Milvus |
| `TOP_N_RERANK` | `5` | Final chunks sent to the LLM |
| `MILVUS_HOST` | `localhost` | Milvus host |
| `MILVUS_PORT` | `19530` | Milvus port |

---

## 🔑 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/ingest` | Upload & ingest a document |
| `POST` | `/api/v1/query` | Ask a question (non-streaming) |
| `POST` | `/api/v1/query/stream` | Ask a question (SSE streaming) |
| `GET` | `/api/v1/stats` | Knowledge base stats |
| `DELETE` | `/api/v1/collection` | Reset the knowledge base |

---

## 🛠️ Troubleshooting

**Milvus won't start**
```bash
docker-compose -f docker/docker-compose.yml down -v
docker-compose -f docker/docker-compose.yml up -d
```

**`Connection refused` on port 19530**
- Wait 30 seconds after `docker-compose up` — Milvus takes time to initialise.

**Out of memory during embedding**
- Reduce `CHUNK_SIZE` and `TOP_K_RETRIEVE` in `.env`

**LLM returns no answer**
- Check your API key is correct in `.env`
- Make sure you've ingested at least one document first

---

## 🗺️ What to build next (resume boosters)

- [ ] **Hybrid search** — combine Milvus dense search with BM25 sparse search
- [ ] **Query expansion** — use the LLM to rewrite vague queries before searching
- [ ] **Multi-level indexing** — document summaries + sentence-level chunks
- [ ] **Auth** — add JWT authentication to the API
- [ ] **Docker Compose for full app** — containerise everything

---

## 📝 Tech Stack

| Component | Technology |
|---|---|
| Vector DB | Milvus 2.3 |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Reranking | CrossEncoder ms-marco-MiniLM-L-6-v2 |
| LLM | OpenAI GPT-4o-mini / Groq Llama 3 |
| API | FastAPI + Uvicorn |
| UI | Streamlit |
| PDF parsing | pdfplumber + PyMuPDF |

---

## 📄 License

MIT
