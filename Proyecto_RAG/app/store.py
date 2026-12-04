"""
ChromaDB vector store.

Stores text chunks and their explicitly generated embeddings.
"""

from pathlib import Path

import chromadb

from app.chunk import Chunk


# Persistent database directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_PATH = PROJECT_ROOT / "chroma"

COLLECTION_NAME = "documents"


class ChromaStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=str(CHROMA_PATH))

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(
        self, chunks: list[Chunk], embeddings: list[list[float]], source: str
    ) -> list[str]:
        """
        Store chunks and their corresponding embeddings.
        """

        if len(chunks) != len(embeddings):
            raise ValueError("The number of chunks and embeddings must match.")

        if not chunks:
            return []

        ids = [f"{source}_{chunk.index}" for chunk in chunks]

        documents = [chunk.text for chunk in chunks]

        metadatas = [
            {
                "source": source,
                "chunk_index": chunk.index,
                "word_count": chunk.word_count,
            }
            for chunk in chunks
        ]

        self.collection.upsert(
            ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas
        )

        return ids

    def query(
        self, embedding: list[float], n_results: int = 3, source: str | None = None
    ) -> list[dict]:
        if n_results <= 0:
            raise ValueError("n_results must be greater than zero.")

        if self.collection.count() == 0:
            return []

        query_args = {
            "query_embeddings": [embedding],
            "n_results": min(n_results, self.collection.count()),
            "include": ["documents", "metadatas", "distances"],
        }

        # Si se especifica un archivo, limitar la búsqueda a su contenido.
        if source is not None:
            query_args["where"] = {"source": source}

        results = self.collection.query(**query_args)

        matches = []

        for i in range(len(results["ids"][0])):
            matches.append(
                {
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                }
            )
        return matches

    def count(self) -> int:
        """Return the number of stored chunks."""

        return self.collection.count()

    def delete_source(self, source: str) -> None:
        """
        Delete all chunks associated with a document source.
        """

        self.collection.delete(where={"source": source})
