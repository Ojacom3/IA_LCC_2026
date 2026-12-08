"""
Interactive map visualization for the Cancun RAG chatbot.
"""

import folium
import streamlit as st
from streamlit_folium import st_folium


def display_locations_map(locations: list[dict], key: str):
    """
    Display geocoded locations on an interactive Folium map.

    Args:
        locations: List of dictionaries containing:
            toponym, latitude, longitude, display_name.
    """

    if not locations:
        st.info("No se encontraron ubicaciones para mostrar en el mapa.")
        return

    # Calculate map center using all available coordinates.
    center_lat = sum(location["latitude"] for location in locations) / len(locations)

    center_lon = sum(location["longitude"] for location in locations) / len(locations)

    # Create map.
    map_object = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=14,
        control_scale=True,
    )

    # Add markers.
    for location in locations:
        latitude = location["latitude"]
        longitude = location["longitude"]

        popup_content = f"""
        <b>{location["toponym"]}</b><br>
        {location.get("display_name", "")}
        """

        folium.Marker(
            location=[latitude, longitude],
            popup=folium.Popup(popup_content, max_width=300),
            tooltip=location["toponym"],
            icon=folium.Icon(
                color="blue",
                icon="map-marker",
            ),
        ).add_to(map_object)

    print(f"Ubicaciones recibidas: {len(locations)}")

    for location in locations:
        print(location["toponym"], location["latitude"], location["longitude"])

    # Display map in Streamlit.
    st_folium(
        map_object,
        # width=350,
        height=350,
        use_container_width=True,
        returned_objects=[],
        key=key,
    )
