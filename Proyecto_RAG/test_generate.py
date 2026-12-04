from app.generate import GeminiGenerator


# Simulated retrieval results.
retrieved_chunks = [
    {
        "id": "cancun_demo.txt_0",
        "text": (
            "Cancún es una ciudad ubicada en el municipio "
            "de Benito Juárez, en Quintana Roo. "
            "El IMPLAN publica información sobre el "
            "desarrollo urbano de Cancún."
        ),
        "metadata": {"source": "cancun_demo.txt", "chunk_index": 0, "word_count": 35},
        "distance": 0.25,
    }
]

question = "¿Qué institución publica información sobre el desarrollo urbano de Cancún?"

# Initialize the generator.
generator = GeminiGenerator()

# Generate the answer.
result = generator.generate_answer(question=question, retrieved_chunks=retrieved_chunks)

print("\nPregunta:", question)
print("\nRespuesta:", result["answer"])
print("\n¿Se abstuvo?:", result["abstained"])
print("\nCitas:")

for citation in result["citations"]:
    print(f"[{citation['index']}] {citation['source']}")
