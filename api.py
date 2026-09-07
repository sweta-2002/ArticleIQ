import os
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from langchain_chroma import Chroma
from langchain_core.messages import SystemMessage, HumanMessage

from main import pipeline, embeddings, llm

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
    article_id: str  

@app.post("/summarize")
def summarize_article(request: URLRequest):
    try:
        result = pipeline.invoke({"url": request.url})

        if result.get("error"):
            return {"error": result["error"]}

        return {
            "summary": result["summary"],
            "article_id": result["article_id"] 
        }
    except Exception as e:
        return {"error": f"Something went wrong: {str(e)}"}

@app.post("/chat")
def chat(request: ChatRequest):
    # FIX 3 — wrap in try/except
    try:
        vectorstore = Chroma(
            persist_directory="./articleiq_db",
            embedding_function=embeddings
        )

        results = vectorstore.similarity_search(
            request.question,
            k=3,
            filter={"article_id": request.article_id}  
        )

        if not results:
            return {"answer": "No relevant content found for this question in the saved article."}

        context = "\n\n".join([r.page_content for r in results])

        response = llm.invoke([
            SystemMessage(content="You are a helpful assistant. Answer based only on the context provided."),
            HumanMessage(content=f"Context:\n\n{context}\n\nQuestion: {request.question}")
        ])

        return {"answer": response.content}

    except Exception as e:
        return {"error": f"Chat failed: {str(e)}"}