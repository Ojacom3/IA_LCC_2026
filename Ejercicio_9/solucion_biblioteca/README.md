# Solución: Encadenamiento en la biblioteca

## Archivos
- `biblioteca.yaml`: hechos y reglas, en el orden solicitado.
- `logic/core.py`: parser, unificación y algoritmos de encadenamiento.
- `main.py`: ejecuta las seis consultas y la prueba adicional de Luis.

## Preparación (Windows PowerShell)
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

## Preparación (macOS/Linux)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

El programa ejecuta las consultas de Ana, Luis y Marta con ambos algoritmos.
Al final también agrega `TieneCredencial(Luis)` en una copia de la base y
ejecuta la prueba adicional solicitada.
