import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

RAIZ_EQUIPO = Path(__file__).resolve().parent.parent
load_dotenv(RAIZ_EQUIPO / ".env")


def cargar_fichas_lugares(ruta_txt: str | Path | None = None) -> list[Document]:
    archivo = Path(ruta_txt) if ruta_txt else (RAIZ_EQUIPO / "datos_mapa" / "fichas_puntos_seguros.txt")
    contenido = archivo.read_text(encoding="utf-8")
    bloques = contenido.split("\n---\n")[1:]
    documentos: list[Document] = []

    for bloque in bloques:
        lineas = [linea.strip() for linea in bloque.strip().splitlines() if ":" in linea]
        campos = {}
        for linea in lineas:
            clave, valor = linea.split(":", 1)
            campos[clave.strip()] = valor.strip()

        if "LATITUD" not in campos or "LONGITUD" not in campos:
            continue

        # Solo información textual del lugar; LATITUD y LONGITUD van en metadata
        texto_embedding = "\n".join([
            f"ID: {campos.get('ID', '')}",
            f"Nombre: {campos.get('Nombre', '')}",
            f"Tipo: {campos.get('Tipo', '')}",
            f"Dirección: {campos.get('Dirección', '')}",
            f"Capacidad (personas): {campos.get('Capacidad (personas)', '')}",
        ])

        capacidad_str = campos.get("Capacidad (personas)", "").strip()
        metadata = {
            "id": campos.get("ID", ""),
            "nombre": campos.get("Nombre", ""),
            "tipo": campos.get("Tipo", ""),
            "direccion": campos.get("Dirección", ""),
            "capacidad": int(capacidad_str) if capacidad_str.isdigit() else 0,
            "lat": float(campos["LATITUD"]),
            "lon": float(campos["LONGITUD"]),
        }

        documentos.append(Document(page_content=texto_embedding, metadata=metadata))

    return documentos


def obtener_vectorstore_lugares(
    ruta_txt: str | Path | None = None,
    persist_dir: str | Path | None = None,
    collection_name: str = "lugares_ruta_segura",
) -> Chroma:
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("No se encontró GOOGLE_API_KEY. Revisa tu archivo .env.")

    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")
    persist_path = Path(persist_dir) if persist_dir else (RAIZ_EQUIPO / "chroma_lugares_db")

    if persist_path.exists() and any(persist_path.iterdir()):
        return Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=str(persist_path),
            collection_metadata={"hnsw:space": "cosine"},
        )

    docs = cargar_fichas_lugares(ruta_txt)
    if not docs:
        raise ValueError("No se cargaron fichas de lugares. Revisa datos_mapa/fichas_puntos_seguros.txt.")

    return Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=str(persist_path),
        collection_metadata={"hnsw:space": "cosine"},
    )


def buscar_lugar(
    texto: str,
    vectorstore: Chroma,
    k: int = 3,
    umbral_ambiguedad: float = 0.03,
    similitud_minima: float = 0.25,
) -> dict:
    resultados = vectorstore.similarity_search_with_score(texto, k=k)
    candidatos = []

    for doc, distancia in resultados:
        similitud = round(max(0.0, min(1.0, 1.0 - float(distancia))), 4)
        candidatos.append({
            "nombre": doc.metadata.get("nombre", ""),
            "lat": float(doc.metadata.get("lat", 0.0)),
            "lon": float(doc.metadata.get("lon", 0.0)),
            "similitud": similitud,
        })

    if not candidatos or candidatos[0]["similitud"] < similitud_minima:
        return {"estado": "no_encontrado", "candidatos": candidatos}

    if len(candidatos) >= 2:
        diferencia = abs(candidatos[0]["similitud"] - candidatos[1]["similitud"])
        if diferencia <= umbral_ambiguedad:
            return {"estado": "ambiguo", "candidatos": candidatos}

    return {"estado": "ok", "candidatos": candidatos}


if __name__ == "__main__":
    docs_prueba = cargar_fichas_lugares()
    print(f"Total de fichas cargadas: {len(docs_prueba)}")
    print("Metadata del primer chunk:", docs_prueba[0].metadata)
    print("Texto embebido del primer chunk:\n", docs_prueba[0].page_content)

    vs = obtener_vectorstore_lugares()

    for consulta in ["Parque La Armenia", "parque en Conocoto", "lugar inexistente en Quito"]:
        print(f"\nConsulta: '{consulta}'")
        print(buscar_lugar(consulta, vs))