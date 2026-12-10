# ArticleIQ

Paste any article URL and get an instant AI powered summary, key points and the people and organisations involved, then ask follow up questions answered only from that article.

ArticleIQ is a retrieval augmented generation (RAG) app built with LangGraph, Chroma, Hugging Face embeddings and Groq, served through a FastAPI backend with a lightweight HTML frontend.

## How it works

```
URL ──► fetch ──► chunk ──► embed ──► summarize ──► summary
                              │
                              ▼
                     Chroma vector store ◄──── /chat (question + article_id)
                                                   │
                                                   ▼
                                        top matching chunks ──► LLM ──► answer
```

1. **fetch**: the article is pulled through [Jina Reader](https://jina.ai/reader), which strips navigation, ads and footers and returns clean text plus the title.
2. **chunk**: the text is split into overlapping chunks (800 characters, 100 overlap) tagged with an `article_id`, the source URL, the title and their position in the article.
3. **embed**: chunks are embedded with `all-MiniLM-L6-v2` and stored in a persistent Chroma collection. Summarising the same URL again replaces the old chunks instead of duplicating them.
4. **summarize**: short articles are sent to the LLM whole; long articles are sampled evenly from start to end so the summary sees the introduction, body and conclusion.
5. **chat**: each question is matched against that article's chunks only (metadata filter on `article_id`) using Maximal Marginal Relevance, so the retrieved passages are relevant but not near duplicates of each other, and the LLM answers strictly from the retrieved excerpts.

## Tech stack

| Layer | Tools |
|---|---|
| Orchestration | LangGraph |
| LLM | Groq (`openai/gpt-oss-120b`) |
| Embeddings | Hugging Face `all-MiniLM-L6-v2` |
| Vector store | Chroma (persistent) |
| Content extraction | Jina Reader |
| Backend | FastAPI, Pydantic |
| Frontend | HTML, CSS, JavaScript, marked, DOMPurify |

## Setup

Requires Python 3.10 or newer.

```bash
git clone <your repo url>
cd articleiq
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # then add your GROQ_API_KEY
```

Get a free Groq API key at [console.groq.com/keys](https://console.groq.com/keys).

## Running

**Web app**

```bash
uvicorn api:app --reload
```

Open [http://localhost:8000](http://localhost:8000). Interactive API docs are at [http://localhost:8000/docs](http://localhost:8000/docs).

**Command line**

```bash
python main.py
```

The first run downloads the embedding model (about 90 MB), so it takes a little longer.

## API

`POST /summarize`

```json
{ "url": "https://example.com/some-article" }
```

Returns `article_id`, `title` and `summary` (Markdown).

`POST /chat`

```json
{ "question": "What did the study find?", "article_id": "3f2a9c1b7d4e" }
```

Returns `answer` (Markdown).

Errors use standard HTTP status codes with a readable `detail` message: 422 for an invalid URL or a page with no readable text, 404 for an unknown article, 429 when the reader is rate limited, 502 or 504 when an upstream service fails.

## Configuration

All settings live in `.env`; see `.env.example` for the full list. The most useful ones:

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | (required) | Groq API key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Model used for summaries and chat |
| `SUMMARY_CHAR_BUDGET` | `12000` | Maximum article characters sent for a summary |
| `CHAT_TOP_K` | `6` | Chunks sent to the model per chat question |
| `CHAT_FETCH_K` | `20` | Candidates considered before diversity filtering (MMR) |
| `JINA_API_KEY` | (empty) | Optional, raises Jina Reader rate limits |

## Limitations

* Pages behind a paywall or login, or that need JavaScript to render, may not return readable text.
* Chat is scoped to the most recently summarised article in the browser session.

## Roadmap

* **Phase 2**: list and reopen saved articles, semantic search across all saved articles, show the source passages behind each answer.
* **Phase 3**: compare multiple articles; filter by topic, author and date.
* **Phase 4**: understand images, diagrams, tables and code snippets with a vision model.
* **Phase 5**: flashcards, quizzes, reading time and difficulty estimates.