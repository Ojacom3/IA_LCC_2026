"""
Google AI embeddings client.

Converts text into numerical vectors using Gemini's
embedding model.
"""

import os

from dotenv import load_dotenv
from google import genai


DEFAULT_MODEL = "gemini-embedding-001"


class GoogleAIEmbedder:
    def __init__(self, model: str = DEFAULT_MODEL):
        load_dotenv()

        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "API key not found. Define GOOGLE_API_KEY in your .env file."
            )

        self.client = genai.Client(api_key=api_key)
        self.model = model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Convert multiple texts into embedding vectors.

        Args:
            texts: List of text strings.

        Returns:
            A list of numerical vectors.
        """

        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("Texts cannot be empty.")

        response = self.client.models.embed_content(
            model=self.model,
            contents=texts,
        )

        if not response.embeddings:
            raise RuntimeError("Google AI returned no embeddings.")

        vectors = [list(embedding.values) for embedding in response.embeddings]

        if len(vectors) != len(texts):
            raise RuntimeError(
                "The number of returned embeddings does not match "
                "the number of input texts."
            )

        return vectors

    def embed_text(self, text: str) -> list[float]:
        """
        Convert a single text into an embedding vector.
        """

        return self.embed_texts([text])[0]
