from pathlib import Path
import re
import pandas as pd


# --------------------------------------------------
# 1. Configuración de rutas
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "documents"

FILES = {
    "LUGARES": DATA_DIR / "lugares_distritos.csv",
    "CALLES Y VIALIDADES": DATA_DIR / "calles_distritos.csv",
    "DIVISIONES TERRITORIALES": DATA_DIR / "divisiones_distritos.csv",
}

# Columnas comunes identificadas en los CSV
NAME_COLUMN = "name"
DISTRICT_COLUMN = "name_2"
OSM_ID_COLUMN = "osm_id"


# --------------------------------------------------
# 2. Lectura y limpieza
# --------------------------------------------------


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig", sep=None, engine="python")

    required_columns = [NAME_COLUMN, DISTRICT_COLUMN]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Falta la columna '{column}' en {path.name}. "
                f"Columnas disponibles: {list(df.columns)}"
            )

    # Eliminar registros sin nombre o sin distrito
    df = df.dropna(subset=required_columns).copy()

    # Normalizar espacios
    df[NAME_COLUMN] = df[NAME_COLUMN].astype(str).str.strip()
    df[DISTRICT_COLUMN] = df[DISTRICT_COLUMN].astype(str).str.strip()

    df = df[(df[NAME_COLUMN] != "") & (df[DISTRICT_COLUMN] != "")]

    # Eliminar identificadores textuales de valores vacíos
    invalid_values = {"nan", "none", "null"}
    df = df[
        ~df[NAME_COLUMN].str.lower().isin(invalid_values)
        & ~df[DISTRICT_COLUMN].str.lower().isin(invalid_values)
    ]

    return df


# --------------------------------------------------
# 3. Agrupación por distrito
# --------------------------------------------------


def collect_data() -> dict:
    districts = {}

    for category, path in FILES.items():
        df = load_csv(path)

        print(f"\nArchivo: {path.name}")
        print(f"Registros con nombre: {len(df)}")

        for district, group in df.groupby(DISTRICT_COLUMN):
            if district not in districts:
                districts[district] = {category: []}

            if category not in districts[district]:
                districts[district][category] = []

            # Conservar nombres únicos
            names = group[NAME_COLUMN].drop_duplicates().tolist()

            districts[district][category].extend(names)

    return districts


# --------------------------------------------------
# 4. Generación de archivos TXT
# --------------------------------------------------


def safe_filename(name: str) -> str:
    name = name.lower().strip()
    name = re.sub(r"[^a-z0-9áéíóúñü]+", "_", name)
    return name.strip("_")


def generate_documents(districts: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for district, categories in districts.items():
        lines = [
            f"INFORMACIÓN GEOGRÁFICA DE {district.upper()}",
            "Municipio: Benito Juárez",
            "Localidad: Cancún",
            "",
        ]

        for category in FILES:
            lines.append(category)

            names = categories.get(category, [])

            # Eliminar duplicados conservando el orden
            names = list(dict.fromkeys(names))

            if names:
                for name in names:
                    lines.append(f"- {name}")
            else:
                lines.append("- Sin información disponible")

            lines.append("")

        content = "\n".join(lines)

        filename = safe_filename(district) + ".txt"
        output_path = OUTPUT_DIR / filename

        output_path.write_text(content, encoding="utf-8")

        print(f"Documento generado: {output_path.name}")


# --------------------------------------------------
# 5. Ejecución principal
# --------------------------------------------------


def main():
    print("Iniciando generación del gazetteer...\n")

    districts = collect_data()

    if not districts:
        print("No se encontraron distritos con información.")
        return

    generate_documents(districts)

    print("\nProceso finalizado.")
    print(f"Distritos encontrados: {len(districts)}")
    print(f"Documentos guardados en: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
