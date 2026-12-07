"""
Generate minimal geographic documents by census block.

Version 3:
- Keeps only named OSM features.
- Includes the census block code (cvegeo).
- Includes the numeric value from manzanas.csv.
- Skips blocks without named geographic features.
- Removes duplicate names within each category.
"""

import csv
from collections import defaultdict
from pathlib import Path


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data/manzanas"
OUTPUT_DIR = BASE_DIR / "documents/manzanas"

BLOCKS_FILE = DATA_DIR / "manzanas.csv"

FEATURE_FILES = {
    "LUGARES": DATA_DIR / "lugares.csv",
    "CALLES": DATA_DIR / "calles.csv",
    "DIVISIONES": DATA_DIR / "divisiones.csv",
}


# ---------------------------------------------------------
# CSV HELPERS
# ---------------------------------------------------------


def read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def normalize_code(value):
    if value is None:
        return None

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    if len(value) == 16 and value.isdigit():
        return value

    return None


# ---------------------------------------------------------
# LOAD CENSUS BLOCKS
# ---------------------------------------------------------


def load_blocks():
    rows = read_csv(BLOCKS_FILE)

    blocks = {}

    for row in rows:
        code = normalize_code(row.get("cvegeo"))

        if not code:
            continue

        blocks[code] = {
            "valor": (row.get("valor") or "").strip(),
        }

    print(f"Census blocks loaded: {len(blocks)}")

    return blocks


# ---------------------------------------------------------
# LOAD NAMED FEATURES
# ---------------------------------------------------------


def load_features(block_codes):

    grouped = {category: defaultdict(set) for category in FEATURE_FILES}

    statistics = {}

    for category, path in FEATURE_FILES.items():
        rows = read_csv(path)

        assigned = 0
        unnamed = 0
        unmatched = 0

        for row in rows:
            name = (row.get("name") or "").strip()

            if not name:
                unnamed += 1
                continue

            code = normalize_code(row.get("cvegeo"))

            if not code or code not in block_codes:
                unmatched += 1
                continue

            grouped[category][code].add(name)
            assigned += 1

        statistics[category] = {
            "records": len(rows),
            "assigned": assigned,
            "unnamed": unnamed,
            "unmatched": unmatched,
        }

    return grouped, statistics


# ---------------------------------------------------------
# GENERATE DOCUMENTS
# ---------------------------------------------------------


def generate_documents(blocks, grouped):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    generated = 0
    skipped = 0

    for code, census in blocks.items():
        categories = {
            category: sorted(grouped[category].get(code, set()))
            for category in FEATURE_FILES
        }

        total_names = sum(len(names) for names in categories.values())

        # Skip blocks without any named geographic feature.
        if total_names == 0:
            skipped += 1
            continue

        lines = [
            f"MANZANA: {census['valor']}",
            "",
        ]

        for category, names in categories.items():
            if not names:
                continue

            lines.append(f"{category}:")

            for name in names:
                lines.append(f"- {name}")

            lines.append("")

        output_file = OUTPUT_DIR / f"{code}.txt"

        output_file.write_text(
            "\n".join(lines).strip() + "\n",
            encoding="utf-8",
        )

        generated += 1

    print("\nDOCUMENT GENERATION COMPLETED")
    print(f"Documents generated: {generated}")
    print(f"Empty blocks skipped: {skipped}")


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------


def main():

    blocks = load_blocks()

    grouped, statistics = load_features(set(blocks.keys()))

    print("\nFEATURE SUMMARY")

    for category, stats in statistics.items():
        print(f"\n{category}")

        for key, value in stats.items():
            print(f"  {key}: {value}")

    generate_documents(blocks, grouped)


if __name__ == "__main__":
    main()
