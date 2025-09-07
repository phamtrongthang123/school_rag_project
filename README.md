# School RAG Project: A-Z Tutorial

> **Transform your school's website search with AI-powered Retrieval-Augmented Generation (RAG)**

This project creates a NotebookLM-like experience for your school website by crawling content and enabling intelligent question-answering using open-source language models like Qwen.

## 🎯 What This Project Does

- **Crawls** your school website to extract all content
- **Processes** content into searchable chunks  
- **Embeds** content using state-of-the-art models
- **Answers** questions using RAG with Qwen/compatible models
- **Provides** source citations for transparency

## 🚀 Quick Start

```bash
# Clone or download this project
cd school_rag_project

# Install dependencies with uv
uv sync

# Run the complete demo
uv run python demo.py

# For interactive mode
uv run python demo.py --interactive
```

## 📋 Prerequisites

- **Python 3.9+** 
- **uv package manager** (`pip install uv`)
- **8GB+ RAM** (for local model inference)
- **Internet connection** (for downloading models)

## 🏗️ Project Structure

```
school_rag_project/
├── pyproject.toml          # Dependencies managed by uv
├── README.md               # This tutorial
├── demo.py                 # Main demo script
├── scripts/
│   ├── crawler.py          # Website crawler
│   └── rag_system.py       # RAG implementation
├── data/                   # Crawled website content
├── vectorstore/            # Embeddings and search index
└── .venv/                  # Virtual environment (auto-created)
```

## 📖 Step-by-Step Tutorial

### Step 1: Environment Setup

First, set up your development environment:

```bash
# Create project directory
mkdir school_rag_project
cd school_rag_project

# Initialize uv project
uv init

# Install all dependencies
uv sync
```

The `pyproject.toml` includes all necessary packages:
- **Web Crawling**: `requests`, `beautifulsoup4`, `scrapy`
- **RAG Framework**: `langchain`, `sentence-transformers`, `faiss-cpu`
- **Language Models**: `transformers`, `torch`, `accelerate`
- **Demo Interface**: `streamlit` (optional)

### Step 2: Understanding the Crawler

The `scripts/crawler.py` implements a polite web crawler:

**Key Features:**
- Respects robots.txt and rate limiting
- Extracts clean text content from HTML
- Handles various page structures automatically
- Saves structured data for RAG processing
- Avoids admin pages and non-content files

**Usage:**
```bash
# Crawl the target website
uv run python scripts/crawler.py
```

**Customization:**
```python
# In crawler.py, modify these settings:
BASE_URL = "http://your-school-website.edu/"
MAX_PAGES = 100  # Adjust based on site size
DELAY = 1.0      # Seconds between requests
```

### Step 3: Understanding the RAG System

The `scripts/rag_system.py` implements the complete RAG pipeline:

**Components:**
1. **Document Processing**: Splits content into optimal chunks
2. **Embeddings**: Uses `BAAI/bge-small-en-v1.5` for semantic search
3. **Vector Store**: FAISS for efficient similarity search
4. **Generation**: Qwen model for natural language responses

**Key Features:**
- Automatic fallback to smaller models for CPU-only systems
- Persistent vector storage (no re-processing needed)
- Source citation and scoring
- Configurable chunk sizes and retrieval parameters

### Step 4: Running Your First Demo

Execute the complete pipeline:

```bash
# Full demo with crawling
uv run python demo.py --url "http://130.184.31.14:8443/" --max-pages 20

# Skip crawling if data exists
uv run python demo.py --skip-crawl

# Interactive question-answering
uv run python demo.py --interactive
```

### Step 5: Testing with the Target Query

The demo automatically tests with: **"how do i use condo partition"**

Expected output:
```
🔍 Query: how do i use condo partition
==================================================
📝 Answer: [Generated answer based on website content]

📚 Sources:
1. Condo Management - http://130.184.31.14:8443/condo
   Snippet: Information about condo partition usage...
```

## 🔧 Customization Guide

### Changing the Target Website

1. **Update the URL** in `demo.py` or use command line:
   ```bash
   uv run python demo.py --url "https://your-school.edu"
   ```

2. **Adjust crawler settings** in `scripts/crawler.py`:
   ```python
   # Increase for larger sites
   MAX_PAGES = 200
   
   # Adjust crawling politeness
   DELAY = 2.0  # Slower for heavily loaded sites
   ```

### Using Different Models

**For embeddings** (in `rag_system.py`):
```python
# Larger, more accurate model
embedding_model = "BAAI/bge-large-en-v1.5"

# Multilingual support
embedding_model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
```

**For generation**:
```python
# Use different Qwen variants
model_name = "Qwen/Qwen2.5-14B-Instruct"  # Larger model
model_name = "Qwen/Qwen2.5-3B-Instruct"   # Smaller, faster
```

### Optimizing Performance

**For better accuracy:**
- Increase `chunk_overlap` in RAG system
- Use larger embedding models
- Increase `top_k` retrieval results

**For faster processing:**
- Reduce `chunk_size` and `max_pages`
- Use smaller language models
- Enable GPU acceleration with CUDA

## 🎛️ Advanced Features

### Web Interface with Streamlit

Create `app.py` for a web interface:

```python
import streamlit as st
from scripts.rag_system import setup_rag_system

st.title("🎓 School Website AI Search")

# Initialize RAG system
if 'rag' not in st.session_state:
    st.session_state.rag = setup_rag_system()

# Chat interface
question = st.text_input("Ask a question about the website:")

if question:
    with st.spinner("Searching..."):
        result = st.session_state.rag.query(question)
    
    st.write("**Answer:**", result['answer'])
    
    with st.expander("Sources"):
        for source in result['sources']:
            st.write(f"- [{source['title']}]({source['url']})")
```

Run with: `uv run streamlit run app.py`

### Integration with Existing Systems

**API Endpoint** (using FastAPI):
```python
from fastapi import FastAPI
from scripts.rag_system import setup_rag_system

app = FastAPI()
rag_system = setup_rag_system()

@app.post("/search")
async def search(question: str):
    return rag_system.query(question)
```

## 🔍 Troubleshooting

### Common Issues

**Out of Memory Errors:**
```python
# Use smaller models or CPU-only inference
model_name = "microsoft/DialoGPT-medium"  # Fallback option
```

**Slow Performance:**
```python
# Reduce processing load
chunk_size = 256      # Smaller chunks
max_pages = 50        # Fewer pages
top_k = 3            # Fewer retrieved documents
```

**Empty Results:**
- Check if crawling succeeded: `ls data/`
- Verify website accessibility: Test URL in browser
- Review crawler logs for errors

**Model Download Issues:**
- Ensure stable internet connection
- Check Hugging Face Hub status
- Use alternative models if needed

## 📊 Performance Metrics

**Typical Processing Times:**
- Crawling 50 pages: 2-5 minutes
- Creating embeddings: 1-3 minutes  
- First query: 10-30 seconds
- Subsequent queries: 2-5 seconds

**Resource Usage:**
- RAM: 4-8GB (depending on model size)
- Storage: 100MB-1GB (embeddings + data)
- CPU: Modern multi-core recommended

## 🔄 Maintenance and Updates

### Refreshing Content

```bash
# Re-crawl website for updated content
rm -rf data/ vectorstore/
uv run python demo.py --url "your-website-url"
```

### Updating Models

```bash
# Update dependencies
uv sync --upgrade

# Clear model cache if needed
rm -rf ~/.cache/huggingface/
```

## 📚 Additional Resources

### Research Papers & References
- **RAG**: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"
- **Qwen**: Official Qwen model documentation
- **FAISS**: Facebook AI Similarity Search documentation

### Alternative Approaches
- **LlamaIndex**: Alternative RAG framework
- **ChromaDB**: Vector database alternative
- **Ollama**: Local model serving

### Scaling Considerations
- **Production Deployment**: Use proper web servers (Gunicorn, Uvicorn)
- **Database Integration**: PostgreSQL with pgvector extension
- **Monitoring**: Add logging and performance metrics

## 🤝 Contributing

This project serves as a foundation. Enhance it by:
- Adding support for more file formats (PDF, DOCX)
- Implementing user feedback loops
- Adding multilingual support
- Creating better evaluation metrics

## 📄 License

Open source project - feel free to adapt for your institution's needs.

---

**🎉 Congratulations!** You've successfully built a RAG-powered search system for your school website. The system now provides intelligent, contextual answers with source citations - a significant improvement over traditional keyword search.

For questions or issues, review the troubleshooting section or examine the detailed logging output from each script.
