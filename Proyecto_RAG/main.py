
from fastapi import FastAPI

app = FastAPI(
    title="RAG API",
    description="API para nuestro sistema RAG",
    version="0.1.0"
)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "message": "RAG API funcionando correctamente"
    }
