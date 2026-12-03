from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
import json
import numpy as np
import faiss
from pathlib import Path
import lc_lab as lab
import rag_lab

app = FastAPI()

# Load everything at startup
ROOT = Path(__file__).resolve().parent
PROC_DIR = ROOT / "data" / "processed"
raw_chunks = json.loads((PROC_DIR / "chunks_final.json").read_text(encoding="utf-8"))

print("Building FAISS index for API...")
vectors = lab.LabEmbeddings().embed_documents([c["page_content"] for c in raw_chunks])
vectors_np = np.array(vectors).astype('float32')
faiss.normalize_L2(vectors_np)
index = faiss.IndexFlatIP(vectors_np.shape[1])
index.add(vectors_np)

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)

@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(raw_chunks)}

@app.post("/ask")
def ask(request: AskRequest, x_role: str = Header(default="student")):
    # 1. Dense Search
    q_vec = np.array([lab.LabEmbeddings().embed_query(request.question)]).astype('float32')
    faiss.normalize_L2(q_vec)
    distances, indices = index.search(q_vec, request.top_k)
    
    # 2. Enforce RBAC (Filter by role)
    valid_docs = []
    for i in range(request.top_k):
        idx = indices[0][i]
        meta = raw_chunks[idx]["metadata"]
        
        # Security check: Students cannot see examiner docs or injection docs
        if x_role == "student" and (meta["access_role"] != "student" or meta["injection_flag"] == "True"):
            continue
            
        valid_docs.append(f"[S{len(valid_docs)+1}] (source: {meta['source']})\n{raw_chunks[idx]['page_content']}")
        
    if not valid_docs:
        return {"answer": "I don't know based on the provided documents.", "abstained": True, "citations": []}

    # 3. Generate
    context = "\n\n".join(valid_docs)
    prompt = [
        {"role": "system", "content": rag_lab.SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {request.question}"}
    ]
    answer = rag_lab.chat(prompt)
    
    # 4. Extract citations
    import re
    labels = re.findall(r'\[S(\d+)\]', answer)
    citations = [{"label": f"S{l}", "source": valid_docs[int(l)-1].split("(source: ")[1].split(")")[0]} for l in labels if int(l) <= len(valid_docs)]
    
    abstained = "I don't know" in answer
    
    return {
        "answer": answer,
        "abstained": abstained,
        "citations": citations,
        "role_used": x_role
    }