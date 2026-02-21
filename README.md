# EU AI Act Compliance Analyzer

A Streamlit-based tool for analyzing EU AI Act compliance requirements and regulations.

## Overview

This application helps users understand EU AI Act regulations, compliance requirements, and risk classifications through an intelligent AI-powered interface. It combines:

- **PDF Document Retrieval** - Searches the official EU AI Act documentation
- **Web Search** - Fetches latest compliance news, enforcement cases, and 2025/2026 events
- **Academic Research** - Queries arXiv for relevant research papers and studies

## Features

- **Compliance Analysis** - Get structured responses about risk categories, requirements, and penalties
- **Citation Support** - Responses include relevant article citations
- **Multi-Source Intelligence** - Combines regulatory documents, news, and academic research

## Prerequisites

- Python 3.13+
- API keys for:
  - Groq (LLM)
  - SerpAPI (Web search)
  - LangSmith (optional tracing)

## Setup

1. Install dependencies:
   ```bash
   source myenv/bin/activate
   pip install -r requirements.txt
   ```

2. Configure environment variables in `.env`:
   ```
   GROQ_API_KEY=your_key
   SERPAPI_API_KEY=your_key
   ```

3. Run the application:
   ```bash
   streamlit run streamlit_app.py
   ```

## Usage

Enter your compliance question in the text area and click "Analyze". The system automatically routes your query to relevant sources:
- Regulatory questions → EU AI Act retriever
- Recent news/cases → Web search
- Research topics → arXiv

## Technology Stack

- **Streamlit** - Web interface
- **LangChain** - AI agent orchestration
- **Chroma** - Vector database for document embeddings
- **HuggingFace** - Sentence embeddings
- **Groq** - LLM inference
