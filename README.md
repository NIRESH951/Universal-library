# ATLAS — Context Window + RAG + Live Web Search Chatbot

A single Streamlit chatbot project that combines Groq answer generation, a context-window manager, document-based Retrieval-Augmented Generation (RAG), and live web search for time-sensitive questions.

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
- Live web search for current facts, news, prices, office holders, and other time-sensitive questions.
- Live web results bypass ChromaDB and prior chat turns so old indexed passages or previous answers cannot override current search results.
- Clickable web sources and publication/update dates where the search provider supplies them.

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
       +---------------------------+
       |                           |
       v                           v
Time-sensitive?               Normal question
       |                           |
      Yes                          v
       |                     Question embedding
       v                           |
Live web search                   v
       |                     ChromaDB retrieval
       v                           |
Live source snippets               |
       |                           |
       +-------------+-------------+
                     v
              Context manager
                     |
                     v
           Groq Chat Completion API
                     |
                     v
          Answer + clickable sources
```

**Important provider split:** Groq generates the answer. Ollama is only used for local embeddings; you do not need to download an Ollama chat model for this combined version.

## Requirements

- Windows, macOS, or Linux.
- Python 3.11 or 3.12 recommended.
- An internet connection for Groq API requests and Python package installation.
- A Groq API key.
- Ollama installed and running locally for document indexing and search.
- Internet access for live web search.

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

You should see `app.py`, `config.py`, `context_manager.py`, `groq_client.py`, `rag.py`, `web_search.py`, and `requirements.txt`.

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

Live web search is installed with the project requirements and works through DDGS without another API key. For a managed search service, optionally add `TAVILY_API_KEY` to `.env`; when configured, ATLAS tries Tavily first and then DDGS if needed.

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

## Live web search

Questions containing time-sensitive language (for example, "now", "today", "latest", or "current") and current office-holder questions (for example, "Who is the CM of Tamil Nadu?") are routed to live web search. These requests do **not** query ChromaDB and do not include earlier chat turns in the Groq prompt, preventing old document passages or stale conversation answers from overriding current search results. ATLAS shows clickable web sources and publication/update dates when available.

DDGS is the default no-key metasearch provider and is configured for India English (`DDGS_REGION=in-en`) by default. Current office-holder questions are expanded with the current year, searched against official-source queries, and cross-checked against recent news. Results that do not explicitly match the requested office and subject are rejected rather than passed to Groq. Configure `TAVILY_API_KEY` for Tavily as the preferred provider; its live-fetch option is enabled. If providers fail or return no relevant sources, ATLAS displays a live-search error and does not silently fall back to old documents.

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
├── web_search.py                # Live-search detection and web source retrieval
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


## Railway Free deployment

See `RAILWAY_FREE_DEPLOYMENT.md`. The Railway Free demo uses Gemini Embeddings 2 rather than hosting Ollama, and disables public visitor uploads until authentication and per-user document isolation are implemented. Local Windows use remains Ollama-based.
