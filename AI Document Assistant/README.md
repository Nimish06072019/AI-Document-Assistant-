# 📄 RAG Document Assistant

A **100% free, local** RAG (Retrieval-Augmented Generation) API.  
Upload any PDF → ask questions → get AI answers powered by **Ollama + qwen3:8b**.  
No API key. No cloud. No cost.

---

## ✅ Stack

| Layer | Tool | Cost |
|---|---|---|
| Web framework | FastAPI | Free |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) | Free |
| Vector search | FAISS | Free |
| LLM | Ollama — qwen3:8b | Free |
| Frontend | Vanilla HTML/CSS/JS | Free |

---

## 🚀 Quick Start

### 1. Install Ollama + pull model
```bash
# Windows / Mac → https://ollama.com/download
# Linux:
curl -fsSL https://ollama.com/install.sh | sh

ollama pull qwen3:8b
```

### 2. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the server
```bash
# Terminal 1 — keep Ollama running
ollama serve

# Terminal 2 — start FastAPI
uvicorn main:app --reload
```

### 4. Open the app
```
http://localhost:8000         → Chat UI
http://localhost:8000/docs    → Swagger API
```

---

## 🐳 Docker

```bash
# Ollama must be running on your host first
ollama serve

# Build and run
docker compose up --build
```

> On Linux, change `host.docker.internal` to `172.17.0.1` in `docker-compose.yml`

---

## 📡 API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Status, model info, chunk count |
| POST | `/upload/` | Upload a PDF (multipart) |
| GET | `/ask/?query=...` | Ask a question |
| DELETE | `/reset/` | Clear index and start fresh |

---

## 🗂️ Project Structure

```
rag_project/
├── main.py                  # FastAPI app — all RAG logic
├── requirements.txt         # Python dependencies
├── Dockerfile               # Multi-stage Docker build
├── docker-compose.yml       # One-command deployment
├── .gitignore
├── static/
│   └── index.html           # Chat frontend
└── README.md
```

---

## ⚙️ Environment Variables

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `qwen3:8b` | Model to use |

---

## 🧠 Architecture

```
PDF Upload
    │
    ▼
pypdf → extract text
    │
    ▼
chunk_text() → 500-char overlapping chunks
    │
    ▼
SentenceTransformer → embeddings
    │
    ▼
FAISS index (saved to disk)

─────────────────────────────

User Question
    │
    ▼
embed query → FAISS search → top-5 chunks
    │
    ▼
Build grounded prompt
    │
    ▼
Ollama (qwen3:8b) → answer
    │
    ▼
JSON response
```
