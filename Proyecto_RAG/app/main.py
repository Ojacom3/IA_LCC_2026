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

from app.generate import GeminiGenerator

from urllib.parse import unquote


app = FastAPI(
    title="RAG API",
    description="API para ingesta y recuperación de información",
    version="0.2.0",
)


# --------------------------------------------------
# Request models
# --------------------------------------------------


class QueryRequest(BaseModel):
    question: str
    top_k: int = Field(default=3, ge=1, le=20)
    source: str | None = None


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

    try:
        # 1. Generate the question embedding.
        embedder = GoogleAIEmbedder()
        question_embedding = embedder.embed_text(question)

        # 2. Retrieve relevant chunks.
        store = ChromaStore()

        results = store.query(
            embedding=question_embedding, n_results=request.top_k, source=request.source
        )

        # 3. Generate an answer using retrieved evidence.
        generator = GeminiGenerator()

        generated = generator.generate_answer(
            question=question, retrieved_chunks=results
        )

        # 4. Return the complete response.
        return {
            "question": question,
            "answer": generated["answer"],
            "abstained": generated["abstained"],
            "citations": generated["citations"],
            "retrieved_count": len(results),
        }

    except Exception as error:
        raise HTTPException(
            status_code=502, detail=f"Error al procesar la consulta: {str(error)}"
        )


@app.delete("/documents/{source}")
def delete_document(source: str):
    source = unquote(source)

    store = ChromaStore()

    existing = store.collection.get(where={"source": source}, include=[])

    if not existing["ids"]:
        raise HTTPException(status_code=404, detail=f"Document '{source}' not found.")

    chunks_deleted = len(existing["ids"])

    store.delete_source(source)

    return {
        "message": "Document deleted successfully.",
        "source": source,
        "chunks_deleted": chunks_deleted,
        "remaining_chunks": store.count(),
    }


@app.get("/documents")
def list_documents():
    store = ChromaStore()

    results = store.collection.get(include=["metadatas"])

    document_counts = {}

    for metadata in results["metadatas"]:
        source = metadata["source"]
        document_counts[source] = document_counts.get(source, 0) + 1

    documents = [
        {"source": source, "chunks": count}
        for source, count in sorted(document_counts.items())
    ]

    return {
        "documents": documents,
        "total_documents": len(documents),
        "total_chunks": store.count(),
    }
