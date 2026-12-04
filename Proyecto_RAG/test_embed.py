from math import sqrt

from app.embed import GoogleAIEmbedder


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot_product = sum(x * y for x, y in zip(a, b))

    norm_a = sqrt(sum(x**2 for x in a))
    norm_b = sqrt(sum(y**2 for y in b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


texts = [
    "La capital de Francia es París.",
    "París es la capital francesa.",
    "La fotosíntesis permite a las plantas transformar luz en energía.",
]

embedder = GoogleAIEmbedder()

vectors = embedder.embed_texts(texts)

print("Cantidad de vectores:", len(vectors))
print("Dimensión del vector:", len(vectors[0]))

print("\nSimilitud entre las dos primeras frases:")
print(cosine_similarity(vectors[0], vectors[1]))

print("\nSimilitud entre la primera y la tercera:")
print(cosine_similarity(vectors[0], vectors[2]))
