from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel
import os
import time
from dotenv import load_dotenv
from collections import defaultdict
from openai import OpenAI
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY not set")

client = OpenAI(api_key=OPENAI_API_KEY)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],           # for early testing, allow all
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# super simple in-memory rate limit: N requests per IP per hour
REQUEST_LIMIT_PER_HOUR = 30
requests_log = defaultdict(list)

from typing import List, Dict

class ChatRequest(BaseModel):
    session_id: str
    page_text: str
    user_message: str
# session_id -> list of {"role": "user"/"assistant", "content": str}
chat_sessions: Dict[str, List[Dict[str, str]]] = defaultdict(list)

class AnalyzeRequest(BaseModel):
    mode: str
    text: str


def rate_limited(ip: str) -> bool:
    now = time.time()
    window_start = now - 3600
    # keep only last hour
    requests_log[ip] = [t for t in requests_log[ip] if t >= window_start]
    if len(requests_log[ip]) >= REQUEST_LIMIT_PER_HOUR:
        return True
    requests_log[ip].append(now)
    return False


def build_prompt(mode: str, text: str) -> str:
    text = text[:8000]  # safety
    if mode == "summary":
        return (
            "Summarize the following text in 5 concise bullet points for a learner:\n\n"
            + text
        )
    elif mode == "explain":
        return (
            "Explain the following text in simpler language for a beginner. "
            "Use short paragraphs and concrete examples:\n\n"
            + text
        )
    elif mode == "quiz":
        return (
            "Read the following text and create 5 question-answer pairs that test understanding. "
            "Number them Q1, Q2, etc. Make questions specific, and include the answers clearly.\n\n"
            + text
        )
    else:
        return "Explain this clearly to a learner:\n\n" + text


@app.post("/analyze")
async def analyze(req: AnalyzeRequest, request: Request):
    client_ip = request.client.host

    if rate_limited(client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Try later.")

    prompt = build_prompt(req.mode, req.text)

    completion = client.chat.completions.create(
        model="gpt-4o-mini",  # or cheaper model
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )

    output = completion.choices[0].message.content
    return {"output": output}
@app.post("/chat")
async def chat(req: ChatRequest, request: Request):
    client_ip = request.client.host
    if rate_limited(client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Try later.")

    session_id = req.session_id
    page_text = req.page_text[:12000]  # safety
    user_message = req.user_message[:2000]

    # Get existing history for this session
    history = chat_sessions[session_id]

    # Trim history so we don't blow up the context
    # (e.g., keep last 8 turns)
    MAX_TURNS = 8
    if len(history) > 2 * MAX_TURNS:
        history = history[-2 * MAX_TURNS :]
        chat_sessions[session_id] = history

    system_prompt = (
        "You are a helpful tutor. You answer questions ONLY using the content from "
        "the given webpage text. If the answer is not in the text, say you don't know.\n\n"
        "Webpage text:\n"
        f"{page_text}\n\n"
        "Now answer the user's questions based on this text."
    )

    # Build messages for the chat completion
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0.3,
    )

    answer = completion.choices[0].message.content

    # Update session memory
    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": answer})
    chat_sessions[session_id] = history

    return {"answer": answer}
