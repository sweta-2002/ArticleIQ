import os
import hashlib
from typing import TypedDict, List

from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.documents import Document
from langchain_community.document_loaders import WebBaseLoader
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, END, START

class AgentState(TypedDict):
    url: str
    article_id: str
    docs: list[Document]
    chunks: list[Document]
    summary: str
    error: str

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.environ.get("GROQ_API_KEY")
)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)

def generate_article_id(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()[:12]

def fetch(state: AgentState) -> AgentState:
    try:
        print("Fetching article........")

        # Jina Reader strips out navbars, footers, ads
        # and returns only the clean article text
        jina_url = f"https://r.jina.ai/{state['url']}"
        loader = WebBaseLoader(jina_url)
        docs = loader.load()

        if not docs or not docs[0].page_content.strip():
            return {"error": "Article loaded but no content found."}

        title = docs[0].metadata.get("title", "No title found")
        print(f"   Title: {title}")
        article_id = generate_article_id(state["url"])
        return {"docs": docs, "article_id": article_id, "error": ""}

    except Exception as e:
        return {"error": f"Failed to fetch article: {str(e)}"}

def chunk(state: AgentState) -> AgentState:
    if state.get("error"):
        return {}
    try:
        print("Splitting as chunks........")
        chunks = splitter.split_documents(state["docs"])
        print(f"   Created {len(chunks)} chunks")
        return {"chunks": chunks}
    except Exception as e:
        return {"error": f"Failed to split article: {str(e)}"}

def embed_and_save(state: AgentState) -> AgentState:
    if state.get("error"):
        return {}
    try:
        print("Embedding and saving to database.....")
        for chunk in state["chunks"]:
            chunk.metadata["article_id"] = state["article_id"]
            chunk.metadata["source_url"] = state["url"]

        Chroma.from_documents(
            documents=state["chunks"],
            embedding=embeddings,
            persist_directory="./articleiq_db"
        )
        print("   Saved!")
        return {}
    except Exception as e:
        return {"error": f"Failed to save to database: {str(e)}"}

def summarize(state: AgentState) -> AgentState:
    if state.get("error"):
        return {}
    try:
        print("Asking Groq......")

        temp_store = Chroma.from_documents(
            documents=state["chunks"],
            embedding=embeddings
        )

        query = "proposed method, our approach, graph network, results, experiments, conclusion"
        best_chunks = temp_store.similarity_search(query, k=6)

        contents = []
        total_chars = 0
        for chunk in best_chunks:
            if total_chars + len(chunk.page_content) > 6000:
                break
            contents.append(chunk.page_content)
            total_chars += len(chunk.page_content)

        gist = "\n\n".join(contents)

        response = llm.invoke([
            SystemMessage(content="You are an intelligent research paper summariser. Focus on what the AUTHORS THEMSELVES propose and contribute in this paper.Ignore descriptions of prior work or background unless directly relevant.Answer based only on the article content provided."),
            HumanMessage(content=f"""Article content:
{gist}

Give me:
1. Summary
2. Key points
3. Important people or companies mentioned""")
        ])
        return {"summary": response.content}

    except Exception as e:
        return {"error": f"Failed to summarise article: {str(e)}"}

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("fetch", fetch)
    graph.add_node("chunks", chunk)
    graph.add_node("embed", embed_and_save)
    graph.add_node("summarize", summarize)

    graph.add_edge(START, "fetch")
    graph.add_edge("fetch", "chunks")
    graph.add_edge("chunks", "embed")
    graph.add_edge("embed", "summarize")
    graph.add_edge("summarize", END)

    return graph.compile()

pipeline = build_graph()

if __name__ == "__main__":
    url = input("Paste article URL: ")
    result = pipeline.invoke({"url": url})
    if result.get("error"):
        print(f"\nError: {result['error']}")
    else:
        print("\n" + "=" * 50)
        print(result["summary"])