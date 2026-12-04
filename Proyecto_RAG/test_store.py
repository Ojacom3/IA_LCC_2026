from app.chunk import chunk_text
from app.embed import GoogleAIEmbedder
from app.store import ChromaStore


# 1. Prepare a small sample document.
document = """
ChromaDB es una base de datos vectorial que permite almacenar
y recuperar información mediante embeddings.

Los embeddings son representaciones numéricas de textos.
Google AI permite generar estas representaciones utilizando
modelos especializados en embeddings.

En un sistema RAG, primero se divide un documento en fragmentos.
Después, cada fragmento se transforma en un vector y se almacena
en una colección para su posterior recuperación.

Cuando un usuario realiza una pregunta, también se genera
un embedding para encontrar los fragmentos más relevantes.
"""

# 2. Split the document into chunks.
chunks = chunk_text(document, chunk_size=25, overlap=5)

print("Fragmentos generados:", len(chunks))

# 3. Generate embeddings with Google AI.
embedder = GoogleAIEmbedder()

texts = [chunk.text for chunk in chunks]
embeddings = embedder.embed_texts(texts)

print("Embeddings generados:", len(embeddings))
print("Dimensión:", len(embeddings[0]))

# 4. Store everything in ChromaDB.
store = ChromaStore()

ids = store.add_chunks(chunks=chunks, embeddings=embeddings, source="demo.txt")

print("\nIDs almacenados:", ids)
print("Total de fragmentos en ChromaDB:", store.count())

# 5. Search for relevant information.
question = "¿Cómo se recupera información en un sistema RAG?"

question_embedding = embedder.embed_text(question)

results = store.query(embedding=question_embedding, n_results=3)

print("\nResultados de búsqueda:")

for result in results:
    print("\nID:", result["id"])
    print("Fuente:", result["metadata"]["source"])
    print("Distancia:", result["distance"])
    print("Texto:", result["text"])
