"""
ArticleIQ pipeline.

A LangGraph pipeline that fetches an article, splits it into chunks,
stores the chunks in a persistent Chroma vector store and writes a summary.

Graph:  START -> fetch -> chunk -> embed -> summarize -> END

Any node can raise PipelineError. LangGraph stops the run and the error
reaches the caller (the CLI below or the FastAPI app in api.py), which
turns it into a readable message and the right HTTP status code.
"""

import hashlib
import logging
import os
from pathlib import Path
from typing import List, TypedDict

import requests
from dotenv import load_dotenv

load_dotenv()

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph

# Configuration (every value can be overridden in .env)

BASE_DIR = Path(__file__).resolve().parent
DB_DIR = os.environ.get("ARTICLEIQ_DB_DIR", str(BASE_DIR / "articleiq_db"))
COLLECTION_NAME = "articles"

GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "100"))

# Upper limit on article text sent to the LLM for the summary.
# About 4 characters per token, so 12000 characters is roughly 3000 tokens.
SUMMARY_CHAR_BUDGET = int(os.environ.get("SUMMARY_CHAR_BUDGET", "12000"))

# Anything shorter than this is treated as a failed extraction
# (paywall, cookie wall, page that needs JavaScript and so on).
MIN_ARTICLE_CHARS = 200
FETCH_TIMEOUT_SECONDS = 30

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("articleiq")

# Fail fast with a clear message instead of a stack trace deep inside the Groq client.
if not os.environ.get("GROQ_API_KEY"):
    raise RuntimeError(
        "GROQ_API_KEY is not set. Copy .env.example to .env and add your Groq API key."
    )


class PipelineError(Exception):
    """An expected failure, with the HTTP status code the API should return."""

    def __init__(self, message: str, status_code: int = 500):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class AgentState(TypedDict, total=False):
    url: str
    article_id: str
    title: str
    docs: List[Document]
    chunks: List[Document]
    summary: str


# Shared resources, created once and reused by the pipeline and the API

llm = ChatGroq(model=GROQ_MODEL, temperature=0.2, api_key=os.environ["GROQ_API_KEY"])
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

# One persistent vector store for the whole app. Opening a new client on every
# request (as the old /chat endpoint did) is slow and can clash with other open handles.
vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=DB_DIR,
)


# Helpers

def generate_article_id(url: str) -> str:
    """Stable ID for a URL, so the same article always maps to the same chunks."""
    return hashlib.md5(url.strip().encode()).hexdigest()[:12]


def article_exists(article_id: str) -> bool:
    found = vectorstore.get(where={"article_id": article_id}, limit=1)
    return bool(found["ids"])


def parse_jina_response(text: str, fallback_title: str) -> tuple[str, str]:
    """
    Jina Reader returns a small header before the article:

        Title: Some headline
        URL Source: https://...
        Markdown Content:
        <the article>

    Pull out the title and keep only the article body, so the header
    lines do not end up inside the first chunk.
    """
    title = fallback_title
    body = text
    for line in text.splitlines()[:10]:
        if line.startswith("Title:"):
            title = line[len("Title:"):].strip() or fallback_title
            break
    marker = "Markdown Content:"
    if marker in text:
        body = text.split(marker, 1)[1]
    return title, body.strip()


def select_chunks_for_summary(chunks: List[Document], budget: int) -> List[Document]:
    """
    Pick the text the LLM will summarise, without any extra embedding work.

    Short article: send everything.
    Long article: take chunks spread evenly from start to end, always keeping
    the first and last chunk, so the summary sees the introduction, the body
    and the conclusion in their original order.
    """
    total = sum(len(c.page_content) for c in chunks)
    if total <= budget:
        return chunks

    average = total / len(chunks)
    count = max(1, int(budget // average))
    if count >= len(chunks):
        return chunks
    if count == 1:
        return [chunks[0]]

    step = (len(chunks) - 1) / (count - 1)
    picked = sorted({round(i * step) for i in range(count)})
    return [chunks[i] for i in picked]


# Graph nodes

def fetch(state: AgentState) -> AgentState:
    url = state["url"].strip()
    logger.info("Fetching %s", url)

    # Jina Reader strips navbars, footers and ads and returns clean article text.
    headers = {"Accept": "text/plain"}
    if os.environ.get("JINA_API_KEY"):  # optional, gives higher rate limits
        headers["Authorization"] = f"Bearer {os.environ['JINA_API_KEY']}"

    try:
        response = requests.get(
            f"https://r.jina.ai/{url}", headers=headers, timeout=FETCH_TIMEOUT_SECONDS
        )
    except requests.Timeout:
        raise PipelineError("The article took too long to load. Try again in a moment.", 504)
    except requests.RequestException as e:
        raise PipelineError(f"Could not reach the article reader: {e}", 502)

    if response.status_code == 429:
        raise PipelineError("The article reader is rate limiting requests. Wait a minute and try again.", 429)
    if response.status_code >= 400:
        raise PipelineError(
            f"Could not load that page (reader returned HTTP {response.status_code}). "
            "Check the URL is correct and publicly accessible.",
            422,
        )

    title, body = parse_jina_response(response.text, fallback_title=url)
    if len(body) < MIN_ARTICLE_CHARS:
        raise PipelineError(
            "No readable article text was found at that URL. "
            "The page may be behind a paywall or login, or need JavaScript to load.",
            422,
        )

    article_id = generate_article_id(url)
    logger.info("Title: %s (%d characters, id %s)", title, len(body), article_id)

    doc = Document(page_content=body, metadata={"source_url": url, "title": title})
    return {"docs": [doc], "article_id": article_id, "title": title, "url": url}


def chunk(state: AgentState) -> AgentState:
    chunks = splitter.split_documents(state["docs"])
    if not chunks:
        raise PipelineError("The article could not be split into readable sections.", 422)

    for i, c in enumerate(chunks):
        c.metadata["article_id"] = state["article_id"]
        c.metadata["source_url"] = state["url"]
        c.metadata["title"] = state["title"]
        c.metadata["chunk_index"] = i

    logger.info("Created %d chunks", len(chunks))
    return {"chunks": chunks}


def embed_and_save(state: AgentState) -> AgentState:
    """
    Save the chunks, replacing any earlier copy of the same article.

    Without this, summarising the same URL twice stored every chunk twice,
    and the duplicates crowded out other passages in chat answers.
    Replacing (rather than skipping) also picks up edits if the article changed.
    """
    article_id = state["article_id"]
    try:
        existing = vectorstore.get(where={"article_id": article_id})
        if existing["ids"]:
            logger.info("Article already saved, replacing %d old chunks", len(existing["ids"]))
            vectorstore.delete(ids=existing["ids"])

        ids = [f"{article_id}_{i}" for i in range(len(state["chunks"]))]
        vectorstore.add_documents(documents=state["chunks"], ids=ids)
    except Exception as e:
        raise PipelineError(f"Failed to save the article to the database: {e}", 500)

    logger.info("Saved %d chunks", len(state["chunks"]))
    return {}


SUMMARY_SYSTEM_PROMPT = """You summarise articles of any kind: news, blog posts, \
opinion pieces, documentation and research papers.
Use only the article text you are given. Do not add outside facts.
Some passages may be missing from the middle of long articles; do not invent what they said.
Write in clear Markdown."""

SUMMARY_USER_PROMPT = """Article title: {title}

Article text:
{text}

Write the following, using these exact Markdown headings:

## Summary
A short paragraph covering what the article is about and its main conclusion.

## Key Points
Five to eight bullet points with the most important facts, arguments or findings.

## People and Organisations
Bullet points naming the important people, companies or organisations and their role in the article. \
If none are mentioned, write "None mentioned"."""


def summarize(state: AgentState) -> AgentState:
    """
    Summarise the article.

    The old version embedded every chunk a second time into a throwaway
    vector store and searched it with a query written for research papers
    ("proposed method, our approach, graph network ..."). That doubled the
    embedding work and picked the wrong passages for news or blog posts.
    """
    selected = select_chunks_for_summary(state["chunks"], SUMMARY_CHAR_BUDGET)
    logger.info("Summarising with %d of %d chunks", len(selected), len(state["chunks"]))
    text = "\n\n".join(c.page_content for c in selected)

    try:
        response = llm.invoke([
            SystemMessage(content=SUMMARY_SYSTEM_PROMPT),
            HumanMessage(content=SUMMARY_USER_PROMPT.format(title=state["title"], text=text)),
        ])
    except Exception as e:
        raise PipelineError(f"The language model request failed: {e}", 502)

    return {"summary": response.content}


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("fetch", fetch)
    graph.add_node("chunk", chunk)
    graph.add_node("embed", embed_and_save)
    graph.add_node("summarize", summarize)

    graph.add_edge(START, "fetch")
    graph.add_edge("fetch", "chunk")
    graph.add_edge("chunk", "embed")
    graph.add_edge("embed", "summarize")
    graph.add_edge("summarize", END)

    return graph.compile()


pipeline = build_graph()


if __name__ == "__main__":
    url = input("Paste article URL: ")
    try:
        result = pipeline.invoke({"url": url})
    except PipelineError as e:
        print(f"\nError: {e.message}")
    else:
        print("\n" + "=" * 50)
        print(result["title"])
        print("=" * 50)
        print(result["summary"])
