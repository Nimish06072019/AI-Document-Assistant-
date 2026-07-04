from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import faiss
import numpy as np
import requests
import os
import shutil
import logging

# ─────────────── SETUP ─────────────── #

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG Document Assistant",
    description="Ask questions over your PDF documents using Ollama (free, local AI).",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

# ─────────────── GLOBALS ─────────────── #

# Embedding model (free, runs locally via sentence-transformers)
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# Ollama — 100% free, no API key, runs on your machine
OLLAMA_URL   = os.getenv("OLLAMA_URL",   "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")

chunks: list[str] = []
index: faiss.IndexFlatL2 | None = None
current_filename: str = ""

FAISS_INDEX_PATH = "index.faiss"
CHUNKS_PATH      = "chunks.npy"
UPLOAD_PATH      = "uploaded.pdf"

# ─────────────── HELPERS ─────────────── #

def read_pdf(file_path: str) -> str:
    """Extract all text from a PDF."""
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text.strip()


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks for better retrieval."""
    result = []
    for i in range(0, len(text), chunk_size - overlap):
        chunk = text[i : i + chunk_size].strip()
        if chunk:
            result.append(chunk)
    return result


def build_index(text_chunks: list[str]) -> faiss.IndexFlatL2:
    """Encode chunks and build a FAISS L2 index."""
    embeddings = embed_model.encode(text_chunks, show_progress_bar=False)
    idx = faiss.IndexFlatL2(embeddings.shape[1])
    idx.add(np.array(embeddings, dtype=np.float32))
    return idx


def save_to_disk(idx: faiss.IndexFlatL2, text_chunks: list[str]) -> None:
    """Persist FAISS index and chunks so they survive restarts."""
    faiss.write_index(idx, FAISS_INDEX_PATH)
    np.save(CHUNKS_PATH, np.array(text_chunks, dtype=object))
    logger.info("Index and chunks saved to disk.")


def load_from_disk() -> tuple[faiss.IndexFlatL2 | None, list[str]]:
    """Load existing index and chunks from disk if available."""
    if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(CHUNKS_PATH):
        idx = faiss.read_index(FAISS_INDEX_PATH)
        saved_chunks = np.load(CHUNKS_PATH, allow_pickle=True).tolist()
        logger.info(f"Loaded existing index: {len(saved_chunks)} chunks.")
        return idx, saved_chunks
    return None, []


def query_ollama(prompt: str) -> str:
    """Send a prompt to the local Ollama model and return the answer."""
    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.2},
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]


# ─────────────── STARTUP ─────────────── #

@app.on_event("startup")
async def startup_event():
    global chunks, index
    loaded_index, loaded_chunks = load_from_disk()
    if loaded_index is not None:
        index = loaded_index
        chunks = loaded_chunks
        logger.info(f"✅ Ready — {len(chunks)} chunks loaded from disk.")
    elif os.path.exists("sample.pdf"):
        text   = read_pdf("sample.pdf")
        chunks = chunk_text(text)
        index  = build_index(chunks)
        save_to_disk(index, chunks)
        logger.info("✅ Indexed sample.pdf on startup.")
    else:
        logger.info("⚠️  No index found. Upload a PDF to get started.")


# ─────────────── ROUTES ─────────────── #

@app.get("/", include_in_schema=False)
def root():
    if os.path.exists("static/index.html"):
        return FileResponse("static/index.html")
    return {"message": "RAG Document Assistant ✅", "docs": "/docs"}


@app.get("/health")
def health():
    """Check API status and what document is loaded."""
    return {
        "status":          "ok",
        "ollama_model":    OLLAMA_MODEL,
        "embed_model":     "all-MiniLM-L6-v2",
        "document_loaded": index is not None,
        "total_chunks":    len(chunks),
        "current_file":    current_filename or "none",
    }


@app.post("/upload/")
async def upload(file: UploadFile = File(...)):
    """Upload a PDF → extract text → build FAISS index."""
    global chunks, index, current_filename

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    with open(UPLOAD_PATH, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        text = read_pdf(UPLOAD_PATH)
        if not text:
            raise HTTPException(status_code=422, detail="No text found in PDF. Is it a scanned image?")

        chunks           = chunk_text(text)
        index            = build_index(chunks)
        current_filename = file.filename
        save_to_disk(index, chunks)

        return {
            "message":  f"'{file.filename}' uploaded and indexed ✅",
            "chunks":   len(chunks),
            "filename": file.filename,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/ask/")
def ask(query: str, top_k: int = 5):
    """Ask a question — retrieves relevant chunks, then queries Ollama."""
    if index is None or not chunks:
        raise HTTPException(status_code=400, detail="No document loaded. Upload a PDF first.")
    if not query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    # 1. Embed query and retrieve top-k chunks
    q_embedding = embed_model.encode([query], show_progress_bar=False)
    distances, indices = index.search(
        np.array(q_embedding, dtype=np.float32),
        min(top_k, len(chunks))
    )
    context = "\n\n".join([chunks[i] for i in indices[0] if i < len(chunks)])

    # 2. Build grounded prompt — /no_think disables Qwen3 thinking mode for speed
    prompt = f"""/no_think
You are a helpful AI document assistant.
Answer ONLY using the context provided below.
If the answer is not found in the context, say exactly: "Not found in document."
Be concise, accurate, and helpful.

Context:
{context}

Question:
{query}
"""

    # 3. Call Ollama
    try:
        answer = query_ollama(prompt)
        return {
            "query":       query,
            "answer":      answer,
            "chunks_used": len(indices[0]),
            "source_file": current_filename or "unknown",
        }
    except requests.exceptions.ConnectionError:
        raise HTTPException(
            status_code=503,
            detail="Ollama is not running. Open a terminal and run: ollama serve"
        )
    except Exception as e:
        logger.error(f"Ollama error: {e}")
        raise HTTPException(status_code=500, detail=f"LLM error: {str(e)}")


@app.delete("/reset/")
def reset():
    """Clear the current index and all uploaded data."""
    global chunks, index, current_filename
    chunks           = []
    index            = None
    current_filename = ""

    for path in [FAISS_INDEX_PATH, CHUNKS_PATH, UPLOAD_PATH]:
        if os.path.exists(path):
            os.remove(path)

    return {"message": "Index cleared. Upload a new PDF to begin."}
