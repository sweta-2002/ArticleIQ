"""
ArticleIQ API.

Run with:  uvicorn api:app --reload
Then open http://localhost:8000
"""

import logging
import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, HttpUrl

from main import BASE_DIR, PipelineError, article_exists, llm, pipeline, vectorstore

logger = logging.getLogger("articleiq.api")

app = FastAPI(title="ArticleIQ", version="1.1.0")

# The frontend is served by this app (same origin), so CORS is not needed by default.
# If you host the frontend somewhere else, list its origin(s) in .env, comma separated:
#   ALLOWED_ORIGINS=https://my-frontend.example.com
allowed_origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]
if allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

# Retrieval for chat uses Maximal Marginal Relevance (MMR):
# fetch CHAT_FETCH_K candidates by similarity, then pick CHAT_TOP_K of them that are
# relevant AND different from each other. Plain similarity search tends to return
# several near identical chunks from one long section and miss the rest of the article.
CHAT_TOP_K = int(os.environ.get("CHAT_TOP_K", "6"))
CHAT_FETCH_K = int(os.environ.get("CHAT_FETCH_K", "20"))
# 1.0 = pure relevance, 0.0 = pure diversity
CHAT_MMR_LAMBDA = float(os.environ.get("CHAT_MMR_LAMBDA", "0.5"))

CHAT_SYSTEM_PROMPT = """You answer questions about one article, using only the excerpts provided.
If the excerpts do not contain the answer, say that the article does not cover it.
Do not use outside knowledge. Keep answers concise and use Markdown where it helps."""


# Request and response models

class URLRequest(BaseModel):
    url: HttpUrl  # rejects anything that is not a valid http or https URL


class SummaryResponse(BaseModel):
    article_id: str
    title: str
    summary: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    article_id: str = Field(min_length=1, max_length=64)


class ChatResponse(BaseModel):
    answer: str


# Routes

@app.get("/", include_in_schema=False)
def read_root():
    # Absolute path, so the app works no matter which folder uvicorn is started from.
    return FileResponse(BASE_DIR / "index.html")


@app.post("/summarize", response_model=SummaryResponse)
def summarize_article(request: URLRequest):
    try:
        result = pipeline.invoke({"url": str(request.url)})
    except PipelineError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message)
    except Exception:
        logger.exception("Unexpected error while summarising %s", request.url)
        raise HTTPException(status_code=500, detail="Something went wrong while summarising the article.")

    return SummaryResponse(
        article_id=result["article_id"],
        title=result["title"],
        summary=result["summary"],
    )


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be empty.")

    if not article_exists(request.article_id):
        raise HTTPException(status_code=404, detail="That article is not saved. Summarise it again first.")

    try:
        results = vectorstore.max_marginal_relevance_search(
            question,
            k=CHAT_TOP_K,
            fetch_k=CHAT_FETCH_K,
            lambda_mult=CHAT_MMR_LAMBDA,
            filter={"article_id": request.article_id},
        )
    except Exception:
        logger.exception("Vector search failed")
        raise HTTPException(status_code=500, detail="Could not search the saved article.")

    if not results:
        return ChatResponse(answer="I couldn't find anything in this article related to that question.")

    # Keep excerpts in article order so the model reads them as connected text.
    results.sort(key=lambda d: d.metadata.get("chunk_index", 0))
    context = "\n\n---\n\n".join(r.page_content for r in results)

    try:
        response = llm.invoke([
            SystemMessage(content=CHAT_SYSTEM_PROMPT),
            HumanMessage(content=f"Article excerpts:\n\n{context}\n\nQuestion: {question}"),
        ])
    except Exception:
        logger.exception("LLM call failed")
        raise HTTPException(status_code=502, detail="The language model did not respond. Try again in a moment.")

    return ChatResponse(answer=response.content)