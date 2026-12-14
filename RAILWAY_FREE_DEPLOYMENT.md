# ATLAS — Railway Free deployment notes

## Architecture used for the Railway Free demo

- Streamlit runs as one Railway service.
- Groq generates chat answers.
- Gemini Embeddings 2 generates document/query embeddings in the cloud. This avoids running an Ollama model inside Railway's 0.5 GB Free service.
- ChromaDB persists under `/data/chroma_db` on the Railway volume.
- `ENABLE_DOCUMENT_UPLOADS=false` is recommended for the public demo because this app currently uses one shared ChromaDB collection and has no authentication or per-user isolation.

The local Windows app remains on Ollama by leaving `EMBEDDING_PROVIDER=ollama`.

## Important Railway Free limitations

Railway Free currently has a $1/month resource allowance, 1 vCPU / 0.5 GB RAM per service, a 0.5 GB volume, and services sleep after 5–10 minutes of inactivity. This is a best-effort portfolio/demo deployment, not production hosting.

## Deploy steps

1. Commit and push this project to GitHub. Ensure `.env` and local `chroma_db` are not committed.
2. Open https://railway.com/new and choose Deploy from GitHub Repo.
3. Select the repository and branch containing the project root (`app.py` and `requirements.txt`).
4. Railway detects the root `Dockerfile` and builds it.
5. Open the service's Variables tab and add:
   - `GROQ_API_KEY` = your newly rotated Groq key
   - `GEMINI_API_KEY` = key from https://aistudio.google.com/app/apikey
   - `EMBEDDING_PROVIDER` = `gemini`
   - `GEMINI_EMBEDDING_MODEL` = `gemini-embedding-2`
   - `GEMINI_EMBEDDING_DIMENSIONS` = `768`
   - `CHROMA_PATH` = `/data/chroma_db`
   - `ENABLE_DOCUMENT_UPLOADS` = `false`
   - `GROQ_MODEL` = `openai/gpt-oss-120b`
   - `GROQ_MAX_RESPONSE_TOKENS` = `1024`
   - `GROQ_TEMPERATURE` = `0.7`
   - `GROQ_SAFETY_MARGIN` = `256`
   - `TAVILY_API_KEY` = optional; DDGS live web search works without this key
6. In the service's Volumes section, add a volume mounted at `/data`. Free volume limit is 0.5 GB.
7. Deploy.
8. In Settings → Networking → Public Networking, choose Generate Domain. Open the generated `https://....up.railway.app` URL.
9. Test plain chat. Document upload should show disabled in public demo mode.

## Secrets and privacy

- Never commit `.env`; add credentials in Railway Variables only.
- Rotate any API key ever shared in a chat, screenshot, commit, or log.
- Gemini's free tier may use submitted content to improve Google's products. Do not process confidential documents with the free tier. Groq also receives the messages and retrieved document excerpts used to generate answers.
- Public demo mode disables visitor uploads. Do not set `ENABLE_DOCUMENT_UPLOADS=true` until you add authentication, per-user Chroma collections, quotas, and document deletion controls.

## Embedding provider behavior

The code uses Ollama locally when `EMBEDDING_PROVIDER=ollama` (default). When Railway sets `EMBEDDING_PROVIDER=gemini`, the app uses Gemini Embedding 2 with 768-dimensional vectors and retrieval-specific task types. A new Railway volume starts with an empty vector collection; there is no need to migrate local Ollama vectors. Do not mix embeddings from different models in one Chroma collection.

## Local run remains Ollama-based

Use your local `.env` with `EMBEDDING_PROVIDER=ollama`, run `ollama pull nomic-embed-text`, and launch `streamlit run app.py`.
