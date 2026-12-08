"""
FastAPI application for the RAG system.

Provides document ingestion and vector retrieval endpoints.
"""

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.chunk import Chunk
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
async def ingest_documents(files: list[UploadFile] = File(...)):

    embedder = GoogleAIEmbedder()
    store = ChromaStore()

    results = []

    for file in files:
        filename = Path(file.filename or "").name
        extension = Path(filename).suffix.lower()

        if extension not in {".txt", ".md"}:
            results.append(
                {
                    "source": filename,
                    "status": "error",
                    "message": "Formato no permitido.",
                }
            )
            continue

        content = await file.read()

        try:
            text = content.decode("utf-8-sig").strip()
        except UnicodeDecodeError:
            results.append(
                {
                    "source": filename,
                    "status": "error",
                    "message": "El archivo no tiene codificación UTF-8.",
                }
            )
            continue

        if not text:
            results.append(
                {
                    "source": filename,
                    "status": "error",
                    "message": "El documento está vacío.",
                }
            )
            continue

        # Un documento representa un distrito completo.
        chunks = [Chunk(index=0, text=text)]

        try:
            embeddings = embedder.embed_texts([chunk.text for chunk in chunks])

            # Reemplazar una versión anterior del documento.
            store.delete_source(filename)

            ids = store.add_chunks(
                chunks=chunks, embeddings=embeddings, source=filename
            )

            results.append(
                {"source": filename, "status": "success", "chunks_added": len(ids)}
            )

        except Exception as error:
            results.append(
                {"source": filename, "status": "error", "message": str(error)}
            )

    return {
        "message": "Proceso de ingesta finalizado.",
        "files_processed": len(results),
        "successful": sum(r["status"] == "success" for r in results),
        "failed": sum(r["status"] == "error" for r in results),
        "results": results,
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
            "locations": generated["locations"],
            "geocoded_locations": generated["geocoded_locations"],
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
