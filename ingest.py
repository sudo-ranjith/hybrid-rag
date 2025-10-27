import os
import sqlite3
from typing import List, Tuple
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
import hashlib
import logging

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("ingest")

# simple PDF + txt loader
def _extract_text(path: str) -> str:
    if path.lower().endswith(".txt"):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    # try PyPDF2
    try:
        from PyPDF2 import PdfReader
        reader = PdfReader(path)
        pages = [p.extract_text() or "" for p in reader.pages]
        return "\n".join(pages)
    except Exception:
        # fallback to raw bytes
        with open(path, "rb") as f:
            return f.read().decode("utf-8", errors="ignore")

# chunk into approx n chars
def _chunk_text(text: str, chunk_size=1000, overlap=200) -> List[str]:
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = min(start + chunk_size, L)
        chunks.append(text[start:end].strip())
        start = max(0, end - overlap)
    return [c for c in chunks if c]

# embeddings: OpenAI or sentence-transformers
def _get_embedder() -> Tuple[callable, int]:
    import os
    if os.getenv("OPENAI_API_KEY"):
        import openai
        model = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
        def embed(texts):
            resp = openai.Embedding.create(input=texts, model=model)
            return [e["embedding"] for e in resp["data"]]
        # dimension will be inferred from returned vector - return -1 as placeholder; callers should inspect length
        return embed, -1
    else:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(os.getenv("SENTENCE_TRANSFORMER", "sentence-transformers/all-MiniLM-L6-v2"))
        return lambda texts: m.encode(texts, show_progress_bar=False).tolist(), m.get_sentence_embedding_dimension()

# ensure registry sqlite
def _init_db(db_path="db.sqlite"):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS registry (
        id TEXT PRIMARY KEY,
        filename TEXT,
        chunk_id INTEGER,
        qdrant_id TEXT,
        text TEXT
    )
    """)
    conn.commit()
    return conn

def ingest_file(path: str, collection_name="bfsI_docs"):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    text = _extract_text(path)
    chunks = _chunk_text(text)
    if not chunks:
        return 0
    embed_fn, dim = _get_embedder()
    try:
        vectors = embed_fn(chunks)
    except Exception as e:
        logger.exception("Embedding failed")
        raise

    # ensure vectors is list-of-lists
    if isinstance(vectors[0], (int, float)):
        # single vector returned for single text? wrap
        vectors = [vectors]

    client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
    # create collection if not exists (non-destructive)
    try:
        client.get_collection(collection_name)
    except Exception:
        vec_size = len(vectors[0])
        client.create_collection(collection_name=collection_name, vectors_config=qmodels.VectorParams(size=vec_size, distance=qmodels.Distance.COSINE))

    points = []
    conn = _init_db()
    cur = conn.cursor()
    for i, (txt, vec) in enumerate(zip(chunks, vectors)):
        uid = hashlib.sha1(f"{os.path.abspath(path)}:{i}".encode()).hexdigest()
        meta = {"filename": os.path.basename(path), "chunk_id": i, "text_preview": txt[:500]}
        points.append(qmodels.PointStruct(id=uid, vector=list(map(float, vec)), payload=meta))
        cur.execute("INSERT OR REPLACE INTO registry (id, filename, chunk_id, qdrant_id, text) VALUES (?, ?, ?, ?, ?)",
                    (uid, os.path.basename(path), i, uid, txt))
    conn.commit()
    # upsert in a single batch (Qdrant client handles chunking)
    client.upsert(collection_name=collection_name, points=points)
    conn.close()
    logger.info("Ingested %d chunks from %s", len(points), path)
    return len(points)
