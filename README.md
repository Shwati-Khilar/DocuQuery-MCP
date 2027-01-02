# DocuQuery MCP

A lightweight **Model Context Protocol (MCP) server** that enables MCP-compatible AI clients to ask natural-language questions about PDF documents and receive context-grounded, source-attributed answers.

DocuQuery MCP uses Retrieval-Augmented Generation (RAG) to retrieve relevant document passages and generate answers using Google's Gemini API.

## Key Features

- **PDF ingestion:** Extracts text from PDFs while preserving page-level metadata using PyMuPDF.
- **Configurable chunking:** Splits extracted text into overlapping chunks for retrieval.
- **Local embeddings:** Uses Sentence Transformers (`all-MiniLM-L6-v2`) to generate embeddings locally.
- **Vector search:** Stores embeddings in persistent ChromaDB and retrieves relevant passages using cosine similarity.
- **Context-grounded answers:** Uses Gemini to generate answers from retrieved document content.
- **Source attribution:** Includes document filenames and page references in generated answers.
- **MCP integration:** Exposes document Q&A and document listing as MCP tools.
- **Evaluation framework:** Includes retrieval benchmarking, chunking experiments, answer-generation testing, and unanswerable-question evaluation.

## Architecture Overview

```text
MCP Client (Cline / Claude Desktop / Compatible Client)
                         |
                   MCP stdio
                         |
                         v
                     server.py
                         |
              +----------+----------+
              |                     |
              v                     v
          qa_tool.py            list_documents
              |
        +-----+------+
        |            |
        v            v
   vector_store.py  Gemini API
        |
   ChromaDB
        |
 Sentence Transformers
        |
   Retrieved Context
        |
        v
   Grounded Answer
   + Source References
```

## RAG Workflow

1. The MCP client calls `query_documents` with a natural-language question.
2. `server.py` delegates the request to `QATool.answer()`.
3. The question is embedded using the local Sentence Transformer model.
4. ChromaDB retrieves the top-k semantically relevant document chunks.
5. A prompt is constructed using the retrieved chunks as numbered context.
6. Gemini generates an answer using the supplied document context.
7. The answer is returned with source references corresponding to the cited retrieved chunks.

## Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| Language | Python | Application development |
| MCP framework | MCP Python SDK | MCP server and tool integration |
| PDF extraction | PyMuPDF | Extract text and page information |
| Embeddings | Sentence Transformers | Local text embeddings |
| Embedding model | all-MiniLM-L6-v2 | Semantic representation |
| Vector database | ChromaDB | Persistent vector storage and similarity search |
| Generation | Google Gemini API | Context-grounded answer generation |
| Configuration | python-dotenv | Environment variable management |

## Key Design Decisions

| Decision | Rationale |
|---|---|
| Local embeddings | Avoids requiring a separate paid embedding API and keeps embedding generation local. |
| ChromaDB | Provides persistent local vector storage and similarity search. |
| PyMuPDF | Supports PDF text extraction while retaining page boundaries. |
| Overlapping chunks | Helps preserve contextual information across chunk boundaries. |
| Gemini | Generates natural-language answers from retrieved document context. |
| MCP stdio | Enables integration with local MCP-compatible AI clients. |
| Numbered source references | Connects generated answer claims to retrieved document passages. |

## Setup

### Requirements

- Python 3.11+
- Google Gemini API key
- MCP-compatible client
- PDFs containing extractable text

### 1. Clone the repository

```bash
git clone https://github.com/Shwati-Khilar/DocuQuery-MCP.git
cd DocuQuery-MCP
```

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

The first run downloads the `all-MiniLM-L6-v2` embedding model.

### 4. Configure the Gemini API key

Copy `.env.example` to `.env` and add your own Gemini API key.

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Never commit `.env` or expose your API key.

### 5. Add PDF documents

Place PDFs you have permission to use in the `pdfs/` directory.

### 6. Ingest documents

```bash
python scripts/ingest.py
```

To clear and rebuild the vector index:

```bash
python scripts/ingest.py --rebuild
```

The MCP server also performs ingestion at startup.

### 7. Test document Q&A

Start an interactive terminal session:

```bash
python scripts/test_query.py
```

Or use the script's direct question mode:

```bash
python scripts/test_query.py "What are the key findings of the report?"
```

### 8. Start the MCP server

```bash
python src/server.py
```

The server communicates over stdio.

## MCP Client Configuration

The `.mcp.json.example` file provides a starting point for configuring an MCP-compatible client.

Example configuration:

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

On Windows, use the virtual environment interpreter:

```text
.venv\Scripts\python.exe
```

Replace the example paths with absolute paths on your system. Configuration locations vary by MCP client.

## MCP Tools

### `query_documents`

Accepts a natural-language question and retrieves relevant PDF content to generate a grounded answer.

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `question` | string | Yes | — | Question about the indexed documents |
| `top_k` | integer | No | `5` | Number of relevant chunks to retrieve |

The response contains the generated answer and a Sources section with cited document filenames and page numbers.

### `list_documents`

Returns the names of PDF documents represented in the vector store.

No arguments are required.

## Evaluation

DocuQuery MCP includes an evaluation framework to examine retrieval performance, chunking configurations, answer generation, and handling of questions that cannot be answered from the available documents.

### Evaluation Dataset

The initial benchmark contains:

- 5 synthetic sample PDFs.
- 25 manually curated questions.
- 20 answerable questions.
- 5 intentionally unanswerable questions.

The benchmark's expected answers, relevant evidence, document names, and page references were checked against extracted PDF text.

### Retrieval Evaluation

Four chunking configurations were compared using the same 20 answerable benchmark questions.

| Chunk Size | Overlap | Chunks | Hit@1 | Hit@3 | Hit@5 | MRR |
|---:|---:|---:|---:|---:|---:|---:|
| 300 | 50 | 89 | 90% | 95% | 95% | 0.9167 |
| 600 | 100 | 41 | 90% | 95% | 100% | 0.9375 |
| 900 | 150 | 25 | 95% | 100% | 100% | 0.9667 |
| 600 | 50 | 36 | 90% | 95% | 100% | 0.9375 |

**Best observed configuration:** 900 characters with 150-character overlap.

This configuration achieved the highest retrieval metrics on the evaluated benchmark. The result is specific to this small synthetic dataset and does not establish that the same configuration will perform best on other document collections.

The normal ingestion defaults remain 600/100.

### Gemini Answer Evaluation

Gemini answer generation was tested using the 20 answerable benchmark questions.

- 20/20 generation calls completed successfully.
- Generated answers were manually reviewed against expected answers and supporting evidence.
- The review identified some incomplete answers and an incorrect interpretation of ground-truth observation counts in one response.

### Unanswerable-Question Evaluation

Five intentionally unanswerable questions were used to assess whether Gemini would acknowledge missing information rather than invent an answer.

- 5/5 correct refusals.
- 0 unsupported answers in the reviewed responses.
- 0 generation failures.

### Citation Handling

Source attribution was refined to display only retrieved passages explicitly referenced by Gemini's numbered citations.

This reduces unrelated entries in the Sources section. Citation selection is based on generated reference markers and does not independently verify that every cited passage supports its associated claim.

### Evaluation Scripts and Results

| File | Purpose |
|---|---|
| `evaluation/benchmark.json` | Initial benchmark questions and expected evidence |
| `evaluation/run_evaluation.py` | Retrieval evaluation |
| `evaluation/run_chunking_experiments.py` | Chunking configuration comparison |
| `evaluation/run_gemini_evaluation.py` | Gemini answer-generation and refusal testing |
| `evaluation/results/` | Saved evaluation outputs |

**Evaluation limitation:** These experiments use a small synthetic benchmark. Results should be interpreted as an initial project-level evaluation, not large-scale or independent validation.

## Project Structure

```text
DocuQuery-MCP/
├── evaluation/
│   ├── benchmark.json
│   ├── run_evaluation.py
│   ├── run_chunking_experiments.py
│   ├── run_gemini_evaluation.py
│   └── results/
├── examples/
│   └── interactions.md
├── pdfs/
│   └── .gitkeep
├── scripts/
│   ├── ingest.py
│   └── test_query.py
├── src/
│   ├── server.py
│   ├── ingestion.py
│   ├── vector_store.py
│   └── qa_tool.py
├── .env.example
├── .gitignore
├── .mcp.json.example
├── requirements.txt
└── README.md
```

## Current Limitations

- Scanned or image-only PDFs require OCR; the current ingestion pipeline extracts selectable PDF text.
- Changed or deleted source PDFs are not automatically reconciled with the existing vector index.
- Retrieval currently uses vector similarity; hybrid keyword retrieval and reranking are not implemented.
- Source references are selected using generated citation markers and are not independently validated.
- The initial evaluation uses a small synthetic document collection.
- There is no standalone web interface; interaction is through an MCP-compatible client.

## Future Improvements

- OCR support for scanned PDFs.
- Stale-document detection and vector index cleanup.
- Hybrid keyword and semantic retrieval.
- Retrieval reranking and relevance filtering.
- More robust citation validation.
- Expanded evaluation on diverse real-world document collections.
- Streaming responses and a lightweight web interface.

## License

Add the appropriate license before distributing or reusing this project.