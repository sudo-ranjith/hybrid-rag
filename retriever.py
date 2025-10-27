import os
from qdrant_client import QdrantClient
import sqlite3
from typing import Tuple, List
import logging

from prompts import build_system_prompt, build_user_prompt
from guardrails import scrub_pii

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("retriever")

# embed same as ingest
def _get_embedder():
    if os.getenv("OPENAI_API_KEY"):
        import openai
        model = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
        def embed(texts):
            resp = openai.Embedding.create(input=texts, model=model)
            return [e["embedding"] for e in resp["data"]]
        return embed
    else:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(os.getenv("SENTENCE_TRANSFORMER", "sentence-transformers/all-MiniLM-L6-v2"))
        return lambda texts: m.encode(texts, show_progress_bar=False).tolist()

def _registry_fetch(ids: List[str], db="db.sqlite"):
    conn = sqlite3.connect(db)
    cur = conn.cursor()
    res = []
    for _id in ids:
        cur.execute("SELECT filename, chunk_id, text FROM registry WHERE id=?", (_id,))
        row = cur.fetchone()
        if row:
            res.append({"id": _id, "filename": row[0], "chunk_id": row[1], "text": row[2]})
    conn.close()
    return res

def _keyword_score(query: str, texts: List[str]):
    qtokens = [t.lower() for t in query.split()]
    scores = []
    for t in texts:
        s = 0
        lt = t.lower()
        for q in qtokens:
            if q in lt:
                s += lt.count(q)
        scores.append(s)
    return scores

# Reciprocal Rank Fusion (RRF) combine two ranked lists (vectors + lexical)
def _rrf_rank(vec_hits, lex_scores):
    # vec_hits: list of tuples (id, score)
    # lex_scores: dict id->score
    rrf_scores = {}
    for rank, (hid, _) in enumerate(vec_hits, start=1):
        rrf_scores[hid] = rrf_scores.get(hid, 0) + 1.0 / (60 + rank)
    # lex: sort by score desc and add ranks
    sorted_lex = sorted(lex_scores.items(), key=lambda x: -x[1])
    for rank, (hid, _) in enumerate(sorted_lex, start=1):
        rrf_scores[hid] = rrf_scores.get(hid, 0) + 1.0 / (60 + rank)
    # return ids sorted
    return sorted(rrf_scores.items(), key=lambda x: -x[1])

def answer_question(question: str, top_k: int = 5, collection="bfsI_docs") -> Tuple[str, List[dict]]:
    client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
    embed_fn = _get_embedder()
    try:
        qvec = embed_fn([question])[0]
    except Exception as e:
        logger.exception("Embedding failed for question")
        raise

    try:
        search_res = client.search(collection_name=collection, query_vector=qvec, limit=top_k)
    except Exception as e:
        logger.exception("Qdrant search failed")
        raise

    if not search_res:
        return "I don't know based on the provided documents.", []

    vec_hits = [(h.id, getattr(h, "score", 0.0)) for h in search_res]
    ids = [h.id for h in search_res]
    docs = _registry_fetch(ids)
    if not docs:
        return "I don't know based on the provided documents.", []

    texts = [d["text"] for d in docs]
    lex_scores_list = _keyword_score(question, texts)
    lex_dict = {d["id"]: s for d, s in zip(docs, lex_scores_list)}
    fused = _rrf_rank(vec_hits, lex_dict)
    # pick top_k
    top = [fid for fid, _ in fused][:top_k]
    top_docs = [next(d for d in docs if d["id"] == tid) for tid in top]

    # limit the size of text included in the prompt per doc to avoid token overflow
    for d in top_docs:
        d["text"] = d["text"][:3000]

    # build prompt
    system = build_system_prompt()
    user = build_user_prompt(question, top_docs)
    user = scrub_pii(user)  # ensure no PII slips in prompts

    # Call LLM (OpenAI chat)
    if os.getenv("OPENAI_API_KEY"):
        import openai
        model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
        try:
            resp = openai.ChatCompletion.create(model=model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], temperature=0.0)
            ans = resp["choices"][0]["message"]["content"].strip()
        except Exception:
            logger.exception("LLM call failed")
            ans = "I don't know based on the provided documents."
    else:
        # deterministic fallback when LLM not configured
        ans = "LLM not configured. Retrieved document previews are returned as citations."

    # prepare citations (filename, chunk_id, preview)
    citations = [{"id": d["id"], "filename": d["filename"], "chunk_id": d["chunk_id"], "preview": d["text"][:500]} for d in top_docs]
    return ans, citations
