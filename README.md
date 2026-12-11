# Context Window + RAG AI Chatbot

A single Streamlit chatbot project that combines the original Groq chatbot interface and context-window manager with document-based Retrieval-Augmented Generation (RAG).

## What is combined

### Preserved from the Groq chatbot
- The Streamlit chat layout and sidebar structure.
- Groq API streaming responses.
- Model selector and model context-window settings.
- Context token estimation and automatic trimming of older conversation turns.
- Live context monitor, warnings, and TXT/JSON chat exports.
- The existing configuration and validation modules.

### Added from the Ollama RAG project
- Multi-file upload for PDF, DOCX, and TXT documents.
- Text extraction and overlapping text chunking.
- Local embeddings through Ollama (`nomic-embed-text`).
- Persistent local vector storage and similarity retrieval through ChromaDB.
- Retrieved source filenames and expandable retrieved excerpts in the chat UI.

## Architecture

```text
PDF / DOCX / TXT
       |
       v
Text extraction (pypdf / python-docx)
       |
       v
Chunking (1,000 characters, 150 overlap)
       |
       v
Ollama embedding model: nomic-embed-text
       |
       v
ChromaDB (local persistent vector store)
       |
User question
       |
       v
Question embedding -> retrieve top matching chunks
       |
       v
Context Manager (retrieved chunks count toward the token budget)
       |
       v
Groq Chat Completion API (streaming)
       |
       v
Answer + source filenames
```

**Important provider split:** Groq generates the answer. Ollama is only used for local embeddings; you do not need to download an Ollama chat model for this combined version.

## Requirements

- Windows, macOS, or Linux.
- Python 3.11 or 3.12 recommended.
- An internet connection for Groq API requests and Python package installation.
- A Groq API key.
- Ollama installed and running locally for document indexing and search.

## Windows setup (PowerShell)

### 1. Extract and open the project

Extract the ZIP into a simple folder, for example:

```powershell
C:\PROJECTS\context_window_rag_chatbot
```

Open that exact folder in VS Code. In the integrated terminal, run:

```powershell
cd C:\PROJECTS\context_window_rag_chatbot
Get-ChildItem
```

You should see `app.py`, `config.py`, `context_manager.py`, `groq_client.py`, `rag.py`, and `requirements.txt`.

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If script activation is blocked in the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure the Groq API key

Copy the example environment file:

```powershell
Copy-Item .env.example .env
```

Open `.env` and replace `your_groq_api_key_here` with your newly created Groq API key. Do not share `.env`, upload it, or commit it to Git.

### 5. Install and prepare Ollama embeddings

Install and start the Ollama desktop application, then run:

```powershell
ollama pull nomic-embed-text
ollama list
```

The combined app needs only `nomic-embed-text` from Ollama. It does not need `llama3.2:3b`, because Groq is used for answer generation.

### 6. Run the chatbot

From the project root, with the virtual environment active:

```powershell
streamlit run app.py
```

Open the local address Streamlit prints, normally:

```text
http://localhost:8501
```

## How to use document RAG

1. Open **Document Library** in the left sidebar.
2. Upload one or more PDF, DOCX, or TXT files.
3. Click **Process and index documents**.
4. Wait for the indexing success messages.
5. Keep **Use uploaded documents in answers** enabled.
6. Ask a question in the chat input.
7. The app embeds the question with the same Ollama embedding model, retrieves the closest chunks from ChromaDB, and adds those excerpts to the Groq request.
8. The assistant displays source filenames and provides an expander with the retrieved excerpts.

You can also switch off **Use uploaded documents in answers** to use the chatbot for normal general conversation.

## Important privacy note

Document parsing, embedding generation, and ChromaDB storage happen locally on your computer. However, when document context is used, the retrieved text excerpts are included in the request sent to the Groq API so that Groq can generate the answer. Do not upload confidential documents unless you are comfortable sending the retrieved excerpts to the configured cloud model provider.

## Project structure

```text
context_window_rag_chatbot/
│
├── app.py                       # Original chat UI + document upload + RAG flow
├── config.py                    # Groq model configuration and validation
├── context_manager.py           # Token estimation and context-window trimming
├── groq_client.py               # Groq streaming API wrapper
├── rag.py                       # Extraction, chunking, Ollama embeddings, ChromaDB
├── requirements.txt              # Combined dependencies
├── .env.example                  # Safe environment template (no API key)
├── .gitignore                    # Excludes secrets, vector DB and local caches
├── UI_COLOR_PLAN.md              # Palette and styling rationale
├── .streamlit/
│   └── config.toml               # Midnight Knowledge theme
└── tests/
    ├── test_config.py
    └── test_context_manager.py
```

## UI design system

The interface uses **Carbon Bloom**, a warm graphite workspace with a chartreuse primary action and lavender document-retrieval accents. The layout prioritizes the core workflow: add documents, build the local index, then ask questions. The main page includes workspace status tiles and a guided first-use state. Context monitoring, model settings, and export tools are grouped into collapsible sections to reduce clutter.

See `UI_COLOR_PLAN.md` for the palette, color meanings, interaction rules, and layout decisions.

## Tests

Run the existing configuration and context-manager tests:

```powershell
pytest -v
```

## Known limitations

- Scanned/image-only PDFs are not OCR-processed. They must contain selectable text.
- Chunking is currently character-based (1,000 characters with 150 characters overlap).
- Retrieval returns the nearest `top_k` chunks; the first version does not yet apply a relevance threshold or reranker.
- ChromaDB persists locally in `chroma_db`. The index remains after restarting the app.
- This is a local-development starter. Before multi-user or production use, add user isolation, document deletion controls, upload-size limits, stronger file validation, OCR where needed, and retrieval evaluation.
