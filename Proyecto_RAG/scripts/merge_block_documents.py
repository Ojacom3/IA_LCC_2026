from pathlib import Path
import math


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_DIR = BASE_DIR / "documents" / "manzanas"
OUTPUT_DIR = BASE_DIR / "documents" / "manzanas_agrupadas"

FILES_PER_DOCUMENT = 100


# ---------------------------------------------------------
# MERGE DOCUMENTS
# ---------------------------------------------------------


def merge_documents():

    files = sorted(INPUT_DIR.glob("*.txt"))

    if not files:
        print("No TXT files found.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_groups = math.ceil(len(files) / FILES_PER_DOCUMENT)

    print(f"Input documents: {len(files)}")
    print(f"Documents per group: {FILES_PER_DOCUMENT}")
    print(f"Expected output documents: {total_groups}")

    for group_index in range(total_groups):
        start = group_index * FILES_PER_DOCUMENT
        end = start + FILES_PER_DOCUMENT

        group = files[start:end]

        contents = []

        for file_path in group:
            content = file_path.read_text(encoding="utf-8").strip()

            if content:
                contents.append(content)

        merged_content = "\n\n---\n\n".join(contents)

        output_file = OUTPUT_DIR / f"manzanas_{group_index + 1:03d}.txt"

        output_file.write_text(merged_content, encoding="utf-8")

        print(f"Created {output_file.name}: {len(group)} source files")

    print("\nMERGING COMPLETED")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Documents generated: {total_groups}")


if __name__ == "__main__":
    merge_documents()
