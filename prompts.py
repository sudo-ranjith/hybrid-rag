def build_system_prompt():
    return (
        "You are a BFSI Knowledge Assistant. Answer concisely, ground claims with citations from provided document excerpts. "
        "If the answer is not supported by the documents, say you don't know and refuse to hallucinate."
    )

def build_user_prompt(question: str, docs: list):
    sb = []
    sb.append(f"Question: {question}\n")
    sb.append("Documents:\n")
    for i, d in enumerate(docs, start=1):
        text = d.get("text", "")
        # safety: limit per-document text length included in prompt
        text = text[:1500]
        sb.append(f"[{i}] filename: {d['filename']} chunk: {d['chunk_id']}\n{text}\n---\n")
    sb.append("Instructions: Provide an answer with numbered citations like [1], [2]. If answer is not found, say 'I don't know based on the provided documents.' Also redact any sensitive data in the answer.")
    return "\n".join(sb)
