# Semantic Document Search

Vector-based semantic search engine for finding relevant content across text documents using sentence embeddings.

## What It Does

- Converts documents into semantic embeddings using sentence transformers
- Performs vector similarity search using FAISS for fast retrieval
- Provides multiple interfaces: REST API, interactive CLI, and RAG-powered chatbot
- Supports multiple document formats: .txt, .pdf, .docx

## Architecture

The system consists of four key components:

1. **Index Builder** (`index_builder.py`) - Processes documents, creates embeddings, and builds FAISS vector index
2. **Search Engine** (`search_engine.py`) - Core semantic search functionality using FAISS for vector similarity
3. **REST API** (`app.py`) - FastAPI server exposing search endpoints
4. **CLI Interfaces** - Interactive search CLI (`cli.py`) and RAG chatbot (`cli_rag.py`)

The pipeline works as follows:
- Documents are chunked into ~400 character segments
- Each chunk is embedded using SentenceTransformers (all-MiniLM-L6-v2)
- Embeddings are stored in a FAISS FlatL2 index
- Queries are embedded and matched against the index using L2 distance

## Tech Stack

- **Python** 3.8+
- **FastAPI** - REST API framework
- **FAISS** - Vector similarity search
- **SentenceTransformers** - Semantic embeddings (all-MiniLM-L6-v2 model)
- **PyPDF2** - PDF text extraction
- **python-docx** - DOCX text extraction
- **Uvicorn** - ASGI server

Optional LLM providers for RAG:
- **Ollama** - Local LLM (free)
- **OpenAI** - GPT models
- **Anthropic** - Claude models

## Prerequisites

- Python 3.8 or higher
- pip package manager
- Optional: Ollama (for RAG chatbot with local LLM)

## Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Add Documents

Place your documents in the `data/` directory:

```bash
# Supports .txt, .pdf, and .docx formats
cp your_document.txt data/
cp your_report.pdf data/
```

### 3. Build Search Index

```bash
python index_builder.py
```

This creates `index.faiss` and `chunks.json` containing the vector embeddings and metadata.

### 4. Run Search Interface

Choose one of three options:

**Option A: REST API Server**

```bash
python app.py
```

Access at `http://localhost:8000/search?q=your+query`

Interactive API docs at `http://localhost:8000/docs`

**Option B: Interactive Search CLI**

```bash
python cli.py
```

Returns raw text chunks matching your query.

**Option C: RAG Chatbot (AI-Generated Answers)**

```bash
# Install Ollama from https://ollama.ai
ollama pull llama3.2

# Run chatbot
python cli_rag.py
```

For cloud LLMs (OpenAI/Anthropic):

```bash
# Copy and edit .env file
cp .env.example .env
# Add your API key to .env

# Install provider
pip install openai  # or: pip install anthropic

# Run with provider
python cli_rag.py --llm openai
python cli_rag.py --llm anthropic
```

## Configuration

### Environment Variables

Create a `.env` file from `.env.example`:

```bash
OPENAI_API_KEY=your_key_here
ANTHROPIC_API_KEY=your_key_here
```

### Application Settings

Edit `config.yaml` to customize:

```yaml
llm:
  provider: ollama  # ollama, openai, anthropic
  temperature: 0.7
  max_tokens: 500

search:
  top_k: 5  # Number of results to return

chunking:
  chunk_size: 400  # Characters per chunk
```

### Adjusting Chunk Size

Modify in `index_builder.py`:

```python
def chunk_text(text: str, chunk_size: int = 400):  # Adjust this value
```

Rebuild index after changes:

```bash
python index_builder.py
```

## How to Run Tests

Currently no automated tests are included. Manual testing:

1. Build index: `python index_builder.py`
2. Test API: `python app.py` then visit `http://localhost:8000/health`
3. Test search: Use CLI or API with sample queries

## Project Structure

```
semantic-document-search/
├── app.py              # FastAPI REST API server
├── cli.py              # Interactive search CLI
├── cli_rag.py          # RAG chatbot with LLM integration
├── index_builder.py    # Document processor and index builder
├── search_engine.py    # Core search functionality
├── config.yaml         # Configuration settings
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
├── .gitignore          # Git ignore patterns
├── data/               # Document storage (user-provided)
│   ├── Machine_Learning/
│   ├── Data_Structures/
│   ├── Operating_Systems/
│   ├── Systems_Engineering/
│   └── Cyber_Security/
└── archive/            # Archived documentation
    ├── README_OLD.md
    └── RAG_SETUP.md
```

## Troubleshooting

### "Search index not found" Error

**Solution:** Run `python index_builder.py` to create the index files.

### "No .txt files found"

**Solution:** Add supported files (.txt, .pdf, .docx) to the `data/` directory.

### Module Import Errors

**Solution:** Install all dependencies:

```bash
pip install -r requirements.txt
```

### Port Already in Use

**Solution:** Change the port in `app.py`:

```python
uvicorn.run(app, host="0.0.0.0", port=8001)
```

### Ollama Connection Error

**Solution:**
1. Install Ollama from https://ollama.ai
2. Pull a model: `ollama pull llama3.2`
3. Ensure Ollama is running

### Poor Quality Results

**Solutions:**
- Increase `top_k` parameter for more results
- Adjust chunk size and rebuild index
- Rephrase your query
- Try different embedding models

## Roadmap / Future Improvements

- Add automated test suite
- Implement chunk overlap for better context
- Add metadata filtering (date, author, category)
- Create web UI
- Support for additional file formats (HTML, Markdown, CSV)
- Hybrid search combining keyword and semantic search
- Query expansion and reranking
- Multi-language support
- Document caching and incremental indexing
- User authentication and access control
- Conversation history for RAG chatbot

## License

TBD
