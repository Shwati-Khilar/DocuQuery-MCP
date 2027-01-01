# DocuQuery MCP

A lightweight **Model Context Protocol (MCP) server** that lets MCP-compatible AI clients ask natural-language questions over a collection of PDF documents and receive grounded, source-attributed answers.

## Architecture overview

```text
MCP Client (Cline / Claude Desktop / other compatible client)
                    |
              MCP stdio transport
                    |
                    v
                server.py
          /          |           \\
         v           v            v
  ingestion.py   qa_tool.py   vector_store.py
  PyMuPDF        RAG prompt   Sentence Transformers
  text cleaning  Gemini API   ChromaDB + cosine search
  chunking       citations    persistent index
```

## Query flow

1. The MCP client calls `query_documents` with a natural-language question.
2. `server.py` delegates to `QATool.answer()`.
3. The question is embedded and the top-k relevant chunks are retrieved from ChromaDB.
4. A prompt is built with the retrieved chunks as numbered context.
5. Gemini generates an answer grounded in the supplied context.
6. The answer is returned with deduplicated source references (document name and page).

## Key design choices

| Decision | Rationale |
|---|---|
| Sentence Transformers (`all-MiniLM-L6-v2`) | Local embeddings; no separate embedding API key required |
| ChromaDB | Persistent local vector storage and similarity search |
| PyMuPDF | PDF text extraction while retaining page boundaries |
| Overlapping chunks (600 characters, 100 overlap) | Helps preserve context across chunk boundaries |
| Gemini 3.5 Flash Lite | Answer generation using retrieved document context |
| MCP stdio | Local communication with compatible MCP clients |

## Setup

### Requirements

- Python 3.11+
- Google Gemini API key
- MCP-compatible client
- PDFs containing extractable text

### 1. Create a virtual environment

**Windows PowerShell**
```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
```

**macOS / Linux**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

The first run downloads the `all-MiniLM-L6-v2` embedding model.

### 3. Configure the API key

Copy `.env.example` to `.env` and add your own Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Never commit `.env` or share your API key.

### 4. Add PDF files

Place PDFs you have permission to use in the `pdfs/` directory.

### 5. Pre-index documents (optional)

```bash
python scripts/ingest.py
```

Use `--rebuild` to clear and recreate the existing vector index:

```bash
python scripts/ingest.py --rebuild
```

The server also ingests PDFs at startup.

### 6. Run a direct Q&A test (optional)

```bash
python scripts/test_query.py "What are the key findings of the report?"
```

Or start an interactive terminal session:

```bash
python scripts/test_query.py
```

### 7. Start the MCP server

```bash
python src/server.py
```

The server communicates over **stdio**.

## MCP client configuration

The `.mcp.json.example` file provides a starting point. Configure your client with the absolute path to the virtual-environment Python interpreter and the absolute path to `src/server.py`.

Example:

```json
{
  "mcpServers": {
    "docuquery-mcp": {
      "command": "/absolute/path/to/DocuQuery-MCP/.venv/bin/python",
      "args": [
        "/absolute/path/to/DocuQuery-MCP/src/server.py"
      ]
    }
  }
}
```

On Windows, use `.venv\\Scripts\\python.exe` as the interpreter path. MCP client configuration locations can vary by client.

## Tool documentation

### `query_documents`

Ask a natural-language question about the indexed PDFs.

| Field | Type | Required | Default | Description |
|---|---|---:|---:|---|
| `question` | string | Yes | — | The question to answer |
| `top_k` | integer | No | `5` | Number of relevant chunks to retrieve |

The tool returns a generated answer and a `Sources` section listing document filenames and page numbers.

### `list_documents`

Returns the names of the PDF documents represented in the vector store. It takes no arguments.

## Example interactions

See [`examples/interactions.md`](examples/interactions.md) for examples of single-document questions, insufficient-context responses, multi-document synthesis, and document listing.

## Project structure

```text
DocuQuery-MCP/
├── pdfs/                    # Add your own PDFs here (contents gitignored)
├── src/
│   ├── server.py            # MCP server entry point and tool handlers
│   ├── ingestion.py         # PDF extraction and chunking
│   ├── vector_store.py      # Embeddings and ChromaDB operations
│   └── qa_tool.py           # Retrieval-augmented answer generation
├── scripts/
│   ├── ingest.py            # Standalone indexing script
│   └── test_query.py        # CLI Q&A test harness
├── examples/
│   └── interactions.md      # Example tool interactions
├── data/                    # Created automatically; gitignored
├── .env.example
├── .gitignore
├── .mcp.json.example
├── requirements.txt
└── README.md
```

## Current limitations

- Scanned/image-only PDFs need OCR; the current ingestion code extracts selectable PDF text.
- The vector index is additive; changed or deleted source PDFs are not automatically reconciled.
- Retrieval uses vector similarity; hybrid keyword retrieval and reranking are not implemented.
- There is no web UI; users interact through an MCP-compatible client.

## Future improvements

- OCR for scanned PDFs.
- Stale-document detection and index cleanup.
- Hybrid keyword and semantic retrieval.
- Retrieval and answer-quality evaluation.
- Streaming responses and a lightweight web interface.
