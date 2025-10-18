import os
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, UploadFile, File, Form
from fastapi import HTTPException
from fastapi import Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import db
from app.vector_index import VectorIndex
from app.lm_client import chat_complete

# Initialize DB and Vector Index

db.init_db()
INDEX = VectorIndex()
INDEX.build_from_chunks(db.fetch_all_chunks())

BASE_SYSTEM_PROMPT = (
    "Eres un asistente útil. Responde de forma concisa y clara en el idioma del usuario. "
    "Cuando haya contexto, úsalo para sustentar tus respuestas y cita brevemente los fragmentos relevantes."
)


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    from_admin: bool = False
    top_k: int = 4
    temperature: float = 0.2
    max_tokens: int = 512


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    context_used: List[Dict[str, Any]]
    taken_by_admin: bool = False


class PromptBody(BaseModel):
    prompt: str


app = FastAPI(title="Agente IA con LM Studio y RAG")

# CORS - permitir en red local
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/api/ingest")
async def ingest_txt(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".txt"):
        raise HTTPException(status_code=400, detail="Solo se permiten archivos .txt")
    content = (await file.read()).decode("utf-8", errors="ignore")
    doc_id, chunks_n = db.insert_document(file.filename, content)
    # Rebuild index after ingestion
    INDEX.build_from_chunks(db.fetch_all_chunks())
    return {"doc_id": doc_id, "chunks": chunks_n}


@app.get("/api/docs")
async def get_docs():
    return db.list_documents()


@app.get("/api/prompt")
async def get_prompt():
    return {"prompt": db.get_setting("extra_prompt", "")}


@app.post("/api/prompt")
async def set_prompt(body: PromptBody):
    db.set_setting("extra_prompt", body.prompt or "")
    return {"ok": True}


@app.get("/api/sessions")
async def sessions():
    return db.list_sessions()


@app.get("/api/sessions/{session_id}/messages")
async def session_messages(session_id: str):
    return db.get_messages(session_id)


class TakeoverBody(BaseModel):
    taken: bool


@app.get("/api/sessions/{session_id}")
async def session_info(session_id: str):
    s = db.get_session(session_id)
    if not s:
        raise HTTPException(status_code=404, detail="Sesión no encontrada")
    return s


@app.post("/api/sessions/{session_id}/takeover")
async def session_takeover(session_id: str, body: TakeoverBody):
    s = db.get_session(session_id)
    if not s:
        raise HTTPException(status_code=404, detail="Sesión no encontrada")
    db.set_session_takeover(session_id, bool(body.taken))
    return {"ok": True, "taken_by_admin": bool(body.taken)}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(body: ChatRequest):
    session_id = body.session_id or db.create_session()

    # Determine role and store incoming message
    role = "admin" if body.from_admin else "user"
    db.add_message(session_id, role, body.message)

    # If admin sent a message, mark session as taken
    if body.from_admin:
        db.set_session_takeover(session_id, True)
        return ChatResponse(session_id=session_id, reply="", context_used=[], taken_by_admin=True)

    # If session taken by admin, don't call LM
    if db.get_session_taken(session_id):
        return ChatResponse(session_id=session_id, reply="", context_used=[], taken_by_admin=True)

    # Build context from vector index
    context_used: List[Dict[str, Any]] = []
    if body.top_k and body.top_k > 0:
        hits = INDEX.query(body.message, top_k=body.top_k)
        for cid, score, text in hits:
            context_used.append({"chunk_id": cid, "score": score, "text": text})

    # Build messages for LM Studio (OpenAI-compatible)
    extra_prompt = db.get_setting("extra_prompt", "")

    lm_messages: List[Dict[str, str]] = [
        {"role": "system", "content": BASE_SYSTEM_PROMPT},
    ]
    if extra_prompt:
        lm_messages.append({"role": "system", "content": f"Instrucciones adicionales: {extra_prompt}"})
    if context_used:
        # Concatenate top contexts
        ctx_text = "\n\n".join([c["text"] for c in context_used])
        lm_messages.append({"role": "system", "content": f"Contexto para responder:\n{ctx_text}"})

    # Include history
    history = db.get_messages(session_id)
    for m in history:
        role_h = m["role"]
        content = m["content"]
        if role_h not in ("user", "assistant", "system"):
            continue
        lm_messages.append({"role": role_h, "content": content})

    try:
        reply = await chat_complete(lm_messages, temperature=body.temperature, max_tokens=body.max_tokens)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Error llamando a LM Studio: {e}")

    # Store assistant reply
    db.add_message(session_id, "assistant", reply)

    return ChatResponse(session_id=session_id, reply=reply, context_used=context_used, taken_by_admin=False)


# Mount static dashboard
static_dir = os.path.join(os.getcwd(), "static")
if not os.path.isdir(static_dir):
    os.makedirs(static_dir, exist_ok=True)
app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
