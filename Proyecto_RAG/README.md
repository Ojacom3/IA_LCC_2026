# Geopy — Asistente geográfico de Cancún

Geopy es un asistente basado en **Retrieval-Augmented Generation (RAG)** diseñado para responder preguntas sobre información geográfica de Cancún y Alfredo V. Bonfil mediante lenguaje natural.

El sistema recupera información de una colección de documentos previamente procesados, genera respuestas utilizando un modelo de lenguaje y extrae las ubicaciones mencionadas para representarlas en un mapa interactivo.

## Arquitectura del sistema

La arquitectura de Geopy se compone de dos procesos principales: la preparación e indexación de documentos y el procesamiento de consultas.

El siguiente diagrama muestra los componentes principales y su interacción.

```mermaid
flowchart TD
    USER["Usuario"] --> UI["Interfaz Streamlit"]
    UI --> API["API FastAPI"]

    subgraph INDEX["Preparación e indexación"]
        DOC["Documentos"] --> CHUNK["División en fragmentos"]
        CHUNK --> EMB["Generación de embeddings"]
        EMB --> STORE["Almacenamiento vectorial"]
        STORE --> DB[("ChromaDB")]
    end

    subgraph QUERY["Procesamiento de consultas"]
        API --> GEN["Generación de respuesta"]
        GEN --> RET["Recuperación de información"]
        RET <--> DB
        RET --> GEM["Google Gemini"]
        GEM --> PARSER["Extracción de ubicaciones"]
        PARSER --> GEO["Geocodificación"]
        GEO --> NOM["Nominatim / OpenStreetMap"]
    end

    GEN --> RESP["Respuesta, citas y ubicaciones"]
    RESP --> API
    API --> UI
    UI --> ANSWER["Respuesta al usuario"]
    UI --> MAP["Mapa interactivo"]
    MAP --> FOL["Folium"]
```

### Flujo general

1. **Indexación:** los documentos se procesan, dividen en fragmentos y convierten en embeddings para almacenarse en ChromaDB.
2. **Consulta:** el usuario introduce una pregunta desde Streamlit.
3. **Recuperación:** FastAPI coordina el procesamiento y recupera los fragmentos relevantes de ChromaDB.
4. **Generación:** Google Gemini utiliza la pregunta y el contexto recuperado para elaborar una respuesta.
5. **Geolocalización:** el sistema identifica los topónimos mencionados y consulta Nominatim para obtener sus coordenadas.
6. **Visualización:** Streamlit presenta la respuesta, las citas y, cuando existen ubicaciones geocodificadas, un mapa interactivo.

## Tecnologías utilizadas

| Tecnología | Función |
|---|---|
| Python | Lenguaje principal del proyecto |
| FastAPI | Desarrollo de la API |
| Streamlit | Interfaz de usuario |
| ChromaDB | Almacenamiento y recuperación vectorial |
| Google Gemini | Embeddings y generación de respuestas |
| OpenStreetMap / Nominatim | Geocodificación |
| Folium | Visualización de mapas interactivos |

## Requisitos

Antes de ejecutar el proyecto, asegúrate de contar con:

- Python 3.10 o superior.
- Git.
- Una clave de API de Google Gemini.
- Conexión a Internet.

## Instalación

### 1. Clonar el repositorio

```bash
git clone https://github.com/Ojacom3/IA_LCC_2026.git
```

Accede al directorio del proyecto:

```bash
cd IA_LCC_2026/Proyecto_RAG
```

### 2. Crear un entorno virtual

En Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

En Linux o macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instalar las dependencias

Con el entorno virtual activado, ejecuta:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Configuración

Geopy utiliza una clave de API de Google Gemini para sus operaciones con modelos de inteligencia artificial.

El proyecto carga automáticamente las variables de entorno definidas en un archivo `.env`.

### 1. Crear el archivo de configuración

Puedes utilizar `.env.example` como plantilla.

En Windows:

```powershell
Copy-Item .env.example .env
```

En Linux o macOS:

```bash
cp .env.example .env
```

### 2. Agregar la clave de API

Abre el archivo `.env` y configura tu clave:

```env
GEMINI_API_KEY=TU_CLAVE_DE_API
```

Sustituye `TU_CLAVE_DE_API` por tu clave personal de Google Gemini.

> **Importante:** No compartas ni subas tu archivo `.env` al repositorio. Este archivo contiene información privada. Utiliza `.env.example` para documentar las variables necesarias sin incluir credenciales reales.

## Ejecución

Geopy utiliza dos procesos independientes: un servidor FastAPI y una interfaz Streamlit. Ambos deben permanecer activos mientras se utiliza la aplicación.

### 1. Iniciar el servidor FastAPI

Abre una terminal desde el directorio `Proyecto_RAG`, activa el entorno virtual y ejecuta:

```bash
uvicorn app.main:app --reload
```

El servidor estará disponible en:

- API: http://127.0.0.1:8000
- Documentación interactiva: http://127.0.0.1:8000/docs

### 2. Iniciar la interfaz Streamlit

Abre una segunda terminal desde el mismo directorio, activa el entorno virtual y ejecuta:

```bash
streamlit run streamlit_app.py
```

La interfaz estará disponible en:

http://localhost:8501

## Uso

Una vez iniciados ambos servicios, puedes comenzar a realizar consultas desde la interfaz de Geopy.

Algunos ejemplos:

- ¿Qué lugares se encuentran en la Supermanzana 1 de Cancún?
- ¿Qué colonias pertenecen a determinada zona?
- ¿Qué ubicaciones se mencionan en relación con una calle?

El sistema genera una respuesta a partir de la información recuperada y muestra las referencias correspondientes. Cuando se identifican ubicaciones que pueden geocodificarse, estas se representan en un mapa interactivo.

## Estructura del proyecto

La organización general de los archivos es la siguiente:

```text
Proyecto_RAG/
│
├── app/
│   ├── chunk.py
│   ├── embed.py
│   ├── generate.py
│   ├── geocoder.py
│   ├── location_parser.py
│   ├── main.py
│   ├── map_view.py
│   └── store.py
│
├── chroma/
│   └── Base de datos vectorial
│
├── data/
│   └── Datos auxiliares
│
├── documents/
│   ├── distritos/
│   ├── manzanas/
│   └── manzanas_agrupadas/
│
├── scripts/
│   └── Scripts de procesamiento e indexación
│
├── ui/
│   └── style.css
│
├── .env.example
├── .gitignore
├── requirements.txt
├── streamlit_app.py
└── README.md
```

### Componentes principales

| Archivo o directorio | Descripción |
|---|---|
| `app/chunk.py` | Procesamiento y división de documentos en fragmentos. |
| `app/embed.py` | Generación de representaciones vectoriales. |
| `app/generate.py` | Recuperación de contexto y generación de respuestas. |
| `app/geocoder.py` | Geocodificación de ubicaciones. |
| `app/location_parser.py` | Extracción de topónimos de las respuestas. |
| `app/main.py` | Configuración y endpoints de FastAPI. |
| `app/map_view.py` | Visualización de ubicaciones en mapas. |
| `app/store.py` | Operaciones de almacenamiento y recuperación vectorial. |
| `chroma/` | Persistencia local de ChromaDB. |
| `data/` | Datos auxiliares del proyecto. |
| `documents/` | Colecciones de documentos geográficos. |
| `scripts/` | Herramientas para generar y procesar documentos. |
| `ui/style.css` | Estilos visuales de la interfaz. |
| `streamlit_app.py` | Punto de entrada de la interfaz Streamlit. |

## Consideraciones

- Es necesario mantener activos FastAPI y Streamlit para utilizar la aplicación.
- La recuperación de información depende de los documentos que hayan sido procesados e indexados previamente.
- La geocodificación requiere conexión a Internet y utiliza el servicio Nominatim de OpenStreetMap.
- El uso de Google Gemini puede estar sujeto a límites y condiciones del proveedor.
- La base de datos vectorial se almacena localmente mediante ChromaDB.

## Evidencias de funcionamiento

### 1. Respuesta desde Streamlit

La siguiente captura muestra una consulta realizada desde la interfaz de usuario, incluyendo la respuesta generada, sus citas y las puntuaciones de recuperación.

![Respuesta de Geopy en Streamlit](evidencias/streamlit_respuesta.png)

### 2. Respuesta desde FastAPI

Esta evidencia muestra la misma consulta procesada directamente mediante la API de FastAPI.

![Respuesta de Geopy desde FastAPI](evidencias/fastapi_respuesta.png)

### 3. Abstención ante consultas fuera del dominio

Se presenta una consulta que no pertenece al dominio geográfico del corpus y la respuesta de abstención del sistema.

![Abstención de Geopy](evidencias/abstencion.png)

## Autoría

Proyecto desarrollado como parte de la asignatura de Inteligencia Artificial de la Licenciatura en Ciencias de la Computación, Universidad Autónoma de Yucatán (UADY).