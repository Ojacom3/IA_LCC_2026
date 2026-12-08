"""
Streamlit interface for the RAG application.

All backend operations are performed through FastAPI.
"""

import requests
import streamlit as st

from urllib.parse import quote

from pathlib import Path

from app.map_view import display_locations_map

# --------------------------------------------------
# Configuration
# --------------------------------------------------

API_URL = "http://127.0.0.1:8000"


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(page_title="Geopy", page_icon="🔎", layout="wide")


def load_css():
    css_path = Path(__file__).parent / "ui" / "style.css"

    with open(css_path, encoding="utf-8") as file:
        st.markdown(
            f"<style>{file.read()}</style>",
            unsafe_allow_html=True,
        )


load_css()

st.title("🔎 Geopy")
st.caption("Asistente geográfico basado en recuperación de información.")


# --------------------------------------------------
# Session state
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# Sidebar: document ingestion
# --------------------------------------------------

with st.sidebar:
    st.header("Gestión de documentos")

    st.write("Incorpora documentos para que el chatbot pueda consultarlos.")

    uploaded_files = st.file_uploader(
        "Selecciona los documentos geográficos",
        type=["txt", "md"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Incorporar documentos"):
        files = [
            ("files", (file.name, file.getvalue(), "text/plain"))
            for file in uploaded_files
        ]

        response = requests.post(f"{API_URL}/ingest", files=files)

        if response.status_code == 200:
            data = response.json()

            st.success(
                f"Proceso finalizado: {data['successful']} documentos incorporados."
            )

            for result in data["results"]:
                if result["status"] == "success":
                    st.write(f"✅ {result['source']}")
                else:
                    st.write(f"❌ {result['source']}: {result['message']}")

            st.rerun()

        else:
            st.error(f"Error: {response.text}")

    st.divider()

    st.header("Documentos indexados")

    try:
        documents_response = requests.get(f"{API_URL}/documents", timeout=15)
        documents_response.raise_for_status()

        documents_data = documents_response.json()
        documents = documents_data["documents"]

        st.caption(
            f"Documentos: {documents_data['total_documents']} "
            f"· Fragmentos: {documents_data['total_chunks']}"
        )

        document_options = ["Todos los documentos"] + [
            document["source"] for document in documents
        ]

        selected_document = st.selectbox(
            "Consultar documentos", options=document_options
        )

        source_filter = (
            None if selected_document == "Todos los documentos" else selected_document
        )

        if source_filter is not None:
            st.caption(
                f"Fragmentos indexados: "
                f"{next(d['chunks'] for d in documents if d['source'] == source_filter)}"
            )

            confirm_delete = st.checkbox(f"Confirmar eliminación de {source_filter}")

            if st.button(
                "Eliminar documento",
                disabled=not confirm_delete,
                use_container_width=True,
            ):
                try:
                    delete_response = requests.delete(
                        f"{API_URL}/documents/{quote(source_filter, safe='')}",
                        timeout=30,
                    )
                    delete_response.raise_for_status()

                    st.success("Documento eliminado correctamente.")
                    st.rerun()

                except requests.RequestException as error:
                    st.error(f"No fue posible eliminar el documento: {error}")

    except requests.RequestException as error:
        source_filter = None
        st.error(f"No fue posible consultar los documentos: {error}")

    if st.button("Limpiar conversación", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption("Backend: FastAPI · ChromaDB · Google AI")


# --------------------------------------------------
# Chat history
# --------------------------------------------------


for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        locations = message.get("geocoded_locations", [])

        if message["role"] == "assistant" and locations:
            left_column, right_column = st.columns([1, 1], gap="medium")

            with left_column:
                st.markdown(message["content"])

                if message.get("citations"):
                    with st.expander("Consultar fuentes"):
                        for citation in message["citations"]:
                            st.markdown(
                                f"**[{citation['index']}] {citation['source']}**"
                            )
                            st.write(citation["text"])

            with right_column:
                st.caption("Ubicaciones mencionadas")
                display_locations_map(
                    locations,
                    key=f"map_{i}",
                )

        else:
            st.markdown(message["content"])

            if message["role"] == "assistant" and message.get("citations"):
                with st.expander("Consultar fuentes"):
                    for citation in message["citations"]:
                        st.markdown(f"**[{citation['index']}] {citation['source']}**")
                        st.write(citation["text"])


# --------------------------------------------------
# Chat input
# --------------------------------------------------

question = st.chat_input("Escribe tu pregunta...")

if question:
    # Display and save user message.
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    # Query the FastAPI backend.
    with st.chat_message("assistant"):
        try:
            with st.spinner("Buscando información..."):
                query_payload = {
                    "question": question,
                    "top_k": 3,
                    "source": source_filter,
                }

                response = requests.post(
                    f"{API_URL}/query", json=query_payload, timeout=180
                )

                response.raise_for_status()
                data = response.json()

            answer = data["answer"]
            citations = data.get("citations", [])
            geocoded_locations = data.get("geocoded_locations", [])

            if geocoded_locations:
                left_column, right_column = st.columns([1, 1], gap="medium")

                with left_column:
                    st.markdown(answer)

                with right_column:
                    st.caption("Ubicaciones mencionadas")
                    display_locations_map(
                        geocoded_locations,
                        key=f"map_{len(st.session_state.messages)}",
                    )

            else:
                st.markdown(answer)

            if data.get("abstained"):
                st.info("No se encontró evidencia suficiente.")

            if citations:
                with st.expander("Consultar fuentes"):
                    for citation in citations:
                        st.markdown(f"**[{citation['index']}] {citation['source']}**")

                        st.write(citation["text"])

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "citations": citations,
                    "geocoded_locations": geocoded_locations,
                }
            )

        except requests.HTTPError as error:
            detail = response.text
            error_message = f"No fue posible procesar la consulta: {detail}"

            st.error(error_message)

            st.session_state.messages.append(
                {"role": "assistant", "content": error_message, "citations": []}
            )

        except requests.RequestException as error:
            error_message = (
                "No se pudo establecer comunicación con FastAPI. "
                "Comprueba que el servidor esté funcionando."
            )

            st.error(f"{error_message}\n\nDetalle: {error}")

            st.session_state.messages.append(
                {"role": "assistant", "content": error_message, "citations": []}
            )

        except (ValueError, KeyError) as error:
            error_message = f"La API devolvió una respuesta inesperada: {error}"

            st.error(error_message)

            st.session_state.messages.append(
                {"role": "assistant", "content": error_message, "citations": []}
            )
