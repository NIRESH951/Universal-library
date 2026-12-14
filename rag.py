"""Document ingestion and retrieval for the local Ollama RAG chatbot."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import chromadb
from docx import Document as WordDocument
from pypdf import PdfReader

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "nomic-embed-text"
DEFAULT_GEMINI_MODEL = "gemini-embedding-2"
DEFAULT_GEMINI_DIMENSIONS = 768
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
EMBED_BATCH_SIZE = 32


def _ollama_embeddings(texts: list[str]) -> list[list[float]]:
    """Create embeddings through Ollama's local /api/embed endpoint."""
    if not texts:
        return []

    ollama_host = os.getenv("OLLAMA_HOST", DEFAULT_OLLAMA_HOST).rstrip("/")
    embedding_model = os.getenv("OLLAMA_EMBEDDING_MODEL", DEFAULT_OLLAMA_MODEL)
    request_body = {
        "model": embedding_model,
        "input": texts,
    }
    request = Request(
        f"{ollama_host}/api/embed",
        data=json.dumps(request_body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=300) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        if exc.code == 404:
            raise RuntimeError(
                f"Ollama could not find embedding model '{embedding_model}'. "
                f"Run: ollama pull {embedding_model}"
            ) from exc
        raise RuntimeError(f"Ollama embedding API returned HTTP {exc.code}: {details[:400]}") from exc
    except URLError as exc:
        raise RuntimeError(
            f"Cannot connect to Ollama at {ollama_host}. Start the Ollama application first."
        ) from exc
    except TimeoutError as exc:
        raise RuntimeError("Ollama embedding request timed out. Try fewer or smaller documents.") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("Ollama returned an invalid embedding response.") from exc

    embeddings = result.get("embeddings")
    if not isinstance(embeddings, list) or len(embeddings) != len(texts):
        raise RuntimeError("Ollama returned an unexpected number of embeddings.")
    return embeddings


@lru_cache(maxsize=1)
def _get_gemini_client(api_key: str):
    """Create one reusable Gemini client per running app process."""
    from google import genai

    return genai.Client(api_key=api_key)


def _gemini_embeddings(texts: list[str], task_type: str) -> list[list[float]]:
    """Create retrieval embeddings through Google's Gemini Embeddings API."""
    if not texts:
        return []

    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add it to the Railway service variables."
        )

    try:
        from google.genai import types

        model = os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_GEMINI_MODEL)
        try:
            dimensions = int(os.getenv("GEMINI_EMBEDDING_DIMENSIONS", str(DEFAULT_GEMINI_DIMENSIONS)))
        except ValueError:
            dimensions = DEFAULT_GEMINI_DIMENSIONS
        if dimensions <= 0:
            dimensions = DEFAULT_GEMINI_DIMENSIONS

        # Use one Content object per text. This keeps items distinct for the
        # Gemini Embedding 2 API and returns one vector per input text.
        contents = [
            types.Content(parts=[types.Part.from_text(text=text)])
            for text in texts
        ]
        result = _get_gemini_client(api_key).models.embed_content(
            model=model,
            contents=contents,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=dimensions,
            ),
        )
        items = getattr(result, "embeddings", None) or []
        embeddings = [item.values for item in items]
        if len(embeddings) != len(texts) or any(not vector for vector in embeddings):
            raise RuntimeError(
                f"Gemini returned {len(embeddings)} embeddings for {len(texts)} input texts."
            )
        return embeddings
    except RuntimeError:
        raise
    except Exception as exc:
        # Avoid printing credentials or request headers in user-facing errors.
        raise RuntimeError(f"Gemini embedding request failed: {type(exc).__name__}: {exc}") from exc


def _create_embeddings(texts: list[str], task_type: str) -> list[list[float]]:
    """Select the local or cloud embedding provider from environment settings."""
    provider = (os.getenv("EMBEDDING_PROVIDER") or "ollama").strip().lower()
    if provider == "ollama":
        return _ollama_embeddings(texts)
    if provider == "gemini":
        return _gemini_embeddings(texts, task_type=task_type)
    raise RuntimeError(
        "Unsupported EMBEDDING_PROVIDER. Choose 'ollama' for local use or 'gemini' for Railway."
    )


def extract_document_text(filename: str, raw_bytes: bytes) -> str:
    """Extract text from supported PDF, DOCX, and TXT uploads."""
    extension = Path(filename).suffix.lower()

    if extension == ".pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        page_text = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                page_text.append(f"[Page {page_number}]\n{text}")
        return "\n\n".join(page_text)

    if extension == ".docx":
        document = WordDocument(io.BytesIO(raw_bytes))
        parts = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                if any(cells):
                    parts.append(" | ".join(cells))
        return "\n".join(parts)

    if extension == ".txt":
        return raw_bytes.decode("utf-8-sig", errors="replace")

    raise ValueError(f"Unsupported file type: {extension or 'no extension'}. Use PDF, DOCX, or TXT.")


def split_into_chunks(text: str) -> list[str]:
    """Split extracted text into overlapping character-based chunks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        return []

    step = CHUNK_SIZE - CHUNK_OVERLAP
    chunks = []
    for start in range(0, len(text), step):
        chunk = text[start : start + CHUNK_SIZE].strip()
        if chunk:
            chunks.append(chunk)
        if start + CHUNK_SIZE >= len(text):
            break
    return chunks


class DocumentRAG:
    """Stores document chunks in ChromaDB and retrieves relevant chunks."""

    def __init__(self) -> None:
        chroma_path = os.getenv("CHROMA_PATH", "chroma_db")
        Path(chroma_path).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=chroma_path)
        self.collection = self.client.get_or_create_collection(
            name="uploaded_documents",
            metadata={"hnsw:space": "cosine"},
        )

    def add_file(self, uploaded_file: Any) -> int:
        filename = Path(uploaded_file.name).name
        raw_bytes = uploaded_file.getvalue()
        extracted_text = extract_document_text(filename, raw_bytes)
        chunks = split_into_chunks(extracted_text)

        if not chunks:
            raise ValueError(
                f"No readable text was found in {filename}. It may be empty or a scanned PDF."
            )

        document_key = hashlib.sha256(filename.encode("utf-8") + raw_bytes).hexdigest()[:24]

        for batch_start in range(0, len(chunks), EMBED_BATCH_SIZE):
            batch = chunks[batch_start : batch_start + EMBED_BATCH_SIZE]
            embeddings = _create_embeddings(batch, task_type="RETRIEVAL_DOCUMENT")
            start_index = batch_start
            ids = [f"{document_key}_chunk_{start_index + offset}" for offset in range(len(batch))]
            metadatas = [
                {"source": filename, "chunk_index": start_index + offset}
                for offset in range(len(batch))
            ]
            self.collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=batch,
                metadatas=metadatas,
            )

        return len(chunks)

    def search(self, question: str, top_k: int = 4) -> list[dict[str, Any]]:
        """Return the top matching document chunks for a question."""
        total_chunks = self.collection.count()
        if total_chunks == 0:
            return []

        query_embedding = _create_embeddings([question], task_type="RETRIEVAL_QUERY")[0]
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total_chunks),
            include=["documents", "metadatas", "distances"],
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        hits = []
        for document, metadata, distance in zip(documents, metadatas, distances):
            metadata = metadata or {}
            hits.append(
                {
                    "text": document,
                    "source": metadata.get("source", "Unknown document"),
                    "chunk_index": metadata.get("chunk_index", 0),
                    "distance": distance,
                }
            )
        return hits

    def list_sources(self) -> list[str]:
        """Return distinct filenames currently represented in the vector collection."""
        records = self.collection.get(include=["metadatas"])
        metadatas = records.get("metadatas") or []
        return sorted(
            {
                metadata.get("source", "Unknown document")
                for metadata in metadatas
                if metadata
            },
            key=str.casefold,
        )

    def count(self) -> int:
        return self.collection.count()
