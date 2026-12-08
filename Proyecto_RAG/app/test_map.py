import streamlit as st

from map_view import display_locations_map


test_locations = [
    {
        "toponym": "Parque de las Palapas",
        "latitude": 21.1619,
        "longitude": -86.8280,
        "display_name": "Parque de las Palapas, Cancún, Quintana Roo, México",
    },
    {
        "toponym": "Avenida Tulum",
        "latitude": 21.1610,
        "longitude": -86.8260,
        "display_name": "Avenida Tulum, Cancún, Quintana Roo, México",
    },
]


st.title("Prueba del mapa - Cancún RAG")

display_locations_map(test_locations)
