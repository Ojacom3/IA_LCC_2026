import re


LOCATION_PATTERN = re.compile(
    r"\[\[LOCATIONS:\s*(.*?)\s*\]\]",
    re.IGNORECASE | re.DOTALL,
)


def parse_locations(response_text: str) -> dict:
    """
    Extract geographic locations from Gemini's response.

    Returns:
        {
            "answer": str,
            "locations": list[str]
        }
    """

    match = LOCATION_PATTERN.search(response_text)

    # No location tag found.
    if not match:
        return {
            "answer": response_text.strip(),
            "locations": [],
        }

    raw_locations = match.group(1).strip()

    # Handle explicit abstention.
    if raw_locations.upper() == "NONE":
        locations = []

    else:
        locations = [
            location.strip()
            for location in raw_locations.split(";")
            if location.strip()
        ]

    # Remove the location tag from the visible answer.
    answer = LOCATION_PATTERN.sub("", response_text).strip()

    return {
        "answer": answer,
        "locations": locations,
    }
