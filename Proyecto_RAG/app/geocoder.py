"""
Nominatim geocoding module.

Receives geographic place names and searches for their
corresponding locations in OpenStreetMap.
"""

import time
import requests


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"

USER_AGENT = "CancunRAG/1.0"

LOCATION_CONTEXT = "Cancún, Quintana Roo, México"

REQUEST_DELAY = 1.1
REQUEST_TIMEOUT = 15

# In-memory cache to avoid repeating requests.
_geocoding_cache = {}

_last_request_time = 0.0


# ---------------------------------------------------------
# GEOCODING
# ---------------------------------------------------------


def geocode_location(toponym: str):
    """
    Search for a geographic location using Nominatim.

    Returns:
        A dictionary with the resolved location,
        or None if no result is found.
    """

    global _last_request_time

    toponym = toponym.strip()

    if not toponym:
        return None

    # Check cache first.
    cache_key = toponym.casefold()

    if cache_key in _geocoding_cache:
        return _geocoding_cache[cache_key]

    # Respect Nominatim's public service usage policy.
    elapsed = time.monotonic() - _last_request_time

    if elapsed < REQUEST_DELAY:
        time.sleep(REQUEST_DELAY - elapsed)

    query = f"{toponym}, {LOCATION_CONTEXT}"

    params = {
        "q": query,
        "format": "jsonv2",
        "addressdetails": 1,
        "limit": 3,
        "countrycodes": "mx",
    }

    headers = {
        "User-Agent": USER_AGENT,
    }

    try:
        response = requests.get(
            NOMINATIM_URL,
            params=params,
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )

        _last_request_time = time.monotonic()

        response.raise_for_status()

        results = response.json()

    except requests.RequestException as error:
        print(f"Nominatim request failed: {error}")
        return None

    except ValueError:
        print("Nominatim returned invalid JSON.")
        return None

    if not results:
        _geocoding_cache[cache_key] = None
        return None

    # Use the highest-ranked result for this first prototype.
    best_result = results[0]

    location = {
        "toponym": toponym,
        "latitude": float(best_result["lat"]),
        "longitude": float(best_result["lon"]),
        "display_name": best_result.get("display_name", ""),
        "osm_type": best_result.get("osm_type"),
        "osm_id": best_result.get("osm_id"),
        "category": best_result.get("category"),
        "type": best_result.get("type"),
    }

    _geocoding_cache[cache_key] = location

    return location


# ---------------------------------------------------------
# MULTIPLE LOCATIONS
# ---------------------------------------------------------


def geocode_locations(toponyms: list[str]) -> list[dict]:
    """
    Geocode a list of geographic place names.
    """

    locations = []

    for toponym in toponyms:
        result = geocode_location(toponym)

        if result:
            locations.append(result)

    return locations
