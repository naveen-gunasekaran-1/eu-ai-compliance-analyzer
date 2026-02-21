import os
import re
from pathlib import Path

import streamlit as st
from langchain.agents import create_agent
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools.arxiv.tool import ArxivQueryRun
from langchain_community.utilities import ArxivAPIWrapper, SerpAPIWrapper
from langchain_community.vectorstores import Chroma
from langchain_core.tools import tool
from langchain_core.tools.retriever import create_retriever_tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

SYSTEM_PROMPT = """You are an EU AI Act compliance analyst.

Use eu_ai_act_retriever for: regulations, articles, risk classifications, compliance requirements
Use web_search for: latest news, 2025/2026 events, enforcement cases
Use arxiv for: research papers, academic studies

Respond with clear structure:
- Risk Category (if applicable)
- Requirements
- Penalties
- Recommendations

Cite articles. No markdown."""

BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "TA-9-2024-0138_EN.pdf"
ENV_PATH = BASE_DIR / ".env"
CHROMA_DIR = BASE_DIR / "chroma_db"

os.environ.setdefault("LANGSMITH_TRACING", "true")
os.environ.setdefault("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
os.environ.setdefault("LANGSMITH_PROJECT", "My First App")


def load_env(path: Path):
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, val = line.split("=", 1)
            if key and val and key not in os.environ:
                os.environ[key] = val.strip().strip('"')


def analyze_intent(query: str):
    q = query.lower()
    temporal = ["latest", "recent", "current", "2025", "2026", "news", "case", "company"]
    academic = ["research", "paper", "study", "academic", "scholar", "arxiv"]
    return {
        "web": any(k in q for k in temporal),
        "arxiv": any(k in q for k in academic)
    }


@st.cache_resource(show_spinner=False)
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


@st.cache_resource(show_spinner=False)
def build_vectorstore(pdf_path: Path):
    emb = load_embeddings()
    if CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir()):
        return Chroma(persist_directory=str(CHROMA_DIR), embedding_function=emb)
    loader = PyPDFLoader(str(pdf_path))
    docs = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(loader.load())
    return Chroma.from_documents(docs, emb, persist_directory=str(CHROMA_DIR))


def build_agent(vectorstore: Chroma, prompt: str):
    retriever_tool = create_retriever_tool(
        vectorstore.as_retriever(search_kwargs={"k": 4}),
        "eu_ai_act_retriever",
        "EU AI Act text, articles, compliance requirements, risk categories"
    )
    
    @tool
    def web_search(query: str) -> str:
        """Latest news, 2025/2026 events, enforcement cases"""
        return SerpAPIWrapper().run(query)
    
    llm = ChatGroq(model_name="qwen/qwen3-32b", temperature=0)
    agent = create_agent(model=llm, tools=[retriever_tool, web_search, ArxivQueryRun(api_wrapper=ArxivAPIWrapper())], system_prompt=prompt)
    agent.verbose = True
    return agent


st.set_page_config(page_title="EU AI Act Analyzer")
load_env(ENV_PATH)

user_input = st.text_area("Query:", key="input", height=100)
button = st.button("Analyze")

if button and user_input:
    if not PDF_PATH.exists() or not os.getenv("GROQ_API_KEY") or not os.getenv("SERPAPI_API_KEY"):
        st.error("Missing PDF or API keys")
    else:
        intent = analyze_intent(user_input)
        llm = ChatGroq(model_name="qwen/qwen3-32b", temperature=0)
        
        if intent["web"]:
            with st.spinner():
                results = SerpAPIWrapper().run(user_input)
                output = llm.invoke(f"Query: {user_input}\n\nWeb: {results}\n\nPlain text response, no markdown.").content
                output = re.sub(r'<tool_call>.*?<tool_call>', '', output, flags=re.DOTALL).strip()
        
        elif intent["arxiv"]:
            with st.spinner():
                results = ArxivQueryRun(api_wrapper=ArxivAPIWrapper()).run(user_input)
                output = llm.invoke(f"Query: {user_input}\n\nArXiv: {results}\n\nPlain text response, no markdown.").content
                output = re.sub(r'<tool_call>.*?<tool_call>', '', output, flags=re.DOTALL).strip()
        
        else:
            with st.spinner():
                agent = build_agent(build_vectorstore(PDF_PATH), SYSTEM_PROMPT)
                response = agent.invoke({"input": user_input})
                msgs = response.get("messages", [])
                output = msgs[-1].content if msgs else response.get("output", "")
        
        st.text_area("Response:", value=output, height=400, disabled=True)