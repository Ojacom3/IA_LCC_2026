"""
FastAPI application for the RAG system.

Provides document ingestion and vector retrieval endpoints.
"""

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.chunk import chunk_text
from app.embed import GoogleAIEmbedder
from app.store import ChromaStore


app = FastAPI(
    title="RAG API",
    description="API para ingesta y recuperación de información",
    version="0.2.0",
)


# --------------------------------------------------
# Request models
# --------------------------------------------------


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=3, gt=0, le=20)


# --------------------------------------------------
# Health check
# --------------------------------------------------


@app.get("/health")
def health_check():
    return {"status": "ok", "message": "RAG API funcionando correctamente"}


# --------------------------------------------------
# Document ingestion
# --------------------------------------------------


@app.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):

    # Validate file extension.
    filename = Path(file.filename or "").name
    extension = Path(filename).suffix.lower()

    if extension not in {".txt", ".md"}:
        raise HTTPException(
            status_code=400, detail="Solo se permiten archivos .txt y .md."
        )

    # Read and decode file content.
    content = await file.read()

    if not content:
        raise HTTPException(status_code=400, detail="El archivo está vacío.")

    try:
        text = content.decode("utf-8-sig").strip()
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=400, detail="No fue posible leer el archivo como UTF-8."
        )

    if not text:
        raise HTTPException(status_code=400, detail="El documento no contiene texto.")

    # Split document into chunks.
    chunks = chunk_text(text, chunk_size=300, overlap=60)

    if not chunks:
        raise HTTPException(
            status_code=400, detail="No se pudieron generar fragmentos."
        )

    # Generate embeddings.
    embedder = GoogleAIEmbedder()
    embeddings = embedder.embed_texts([chunk.text for chunk in chunks])

    # Store chunks and embeddings.
    store = ChromaStore()

    # Remove the previous version if this filename was ingested before.
    store.delete_source(filename)

    ids = store.add_chunks(chunks=chunks, embeddings=embeddings, source=filename)

    return {
        "message": "Documento incorporado correctamente.",
        "source": filename,
        "chunks_added": len(ids),
        "total_chunks": store.count(),
    }


# --------------------------------------------------
# Information retrieval
# --------------------------------------------------


@app.post("/query")
def query_documents(request: QueryRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía.")

    # Generate the question embedding.
    embedder = GoogleAIEmbedder()
    question_embedding = embedder.embed_text(question)

    # Retrieve relevant chunks.
    store = ChromaStore()

    results = store.query(embedding=question_embedding, n_results=request.top_k)

    return {"question": question, "retrieved_count": len(results), "results": results}
