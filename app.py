from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import Optional, List
import os
import logging
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("bfsI-rag")

app = FastAPI(title="bfsI-rag")

class AskRequest(BaseModel):
    question: str
    top_k: Optional[int] = 5

class AskResponse(BaseModel):
    answer: str
    citations: List[dict]

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", 20 * 1024 * 1024))  # 20MB default
ALLOWED_EXT = {".pdf", ".txt"}

@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    # save uploaded file
    os.makedirs("sample_docs", exist_ok=True)
    fname = Path(file.filename).name
    dest = os.path.join("sample_docs", fname)
    contents = await file.read()
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large")
    if Path(fname).suffix.lower() not in ALLOWED_EXT:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {Path(fname).suffix}")
    with open(dest, "wb") as f:
        f.write(contents)
    try:
        count = ingest_file(dest)
        logger.info("Ingested %d chunks from %s", count, fname)
        return {"status": "ok", "ingested_chunks": count, "filename": fname}
    except Exception as e:
        logger.exception("Ingest failed")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    q = req.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Empty question")
    # guardrails: policy refusal
    allowed, reason = check_policy(q)
    if not allowed:
        raise HTTPException(status_code=403, detail=reason)
    # scrub PII in question for logs / prompts
    q_scrub = scrub_pii(q)
    try:
        answer, citations = answer_question(q_scrub, top_k=req.top_k)
        return {"answer": answer, "citations": citations}
    except Exception as e:
        logger.exception("Error answering question")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health():
    return {"status": "ok"}