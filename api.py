import os
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from langchain_chroma import Chroma

print("GROQ KEY:", os.environ.get("GROQ_API_KEY"))
# ← import everything from main.py instead of rewriting it
from main import pipeline, embeddings, llm

from langchain_core.messages import SystemMessage, HumanMessage

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return FileResponse("index.html")

class URLRequest(BaseModel):
    url: str

class ChatRequest(BaseModel):
    question: str

@app.post("/summarize")
def summarize_article(request: URLRequest):
    result = pipeline.invoke({"url": request.url})
    return {"summary": result["summary"]}

@app.post("/chat")
def chat(request: ChatRequest):
    vectorstore = Chroma(
        persist_directory="./articleiq_db",
        embedding_function=embeddings
    )
    results = vectorstore.similarity_search(request.question, k=3)
    context = "\n\n".join([r.page_content for r in results])

    response = llm.invoke([
        SystemMessage(content="You are a helpful assistant. Answer based only on the context provided."),
        HumanMessage(content=f"Context:\n\n{context}\n\nQuestion: {request.question}")
    ])

    return {"answer": response.content}