import base64
from io import BytesIO
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from PIL import Image

RAIZ_EQUIPO = Path(__file__).resolve().parent.parent
load_dotenv(RAIZ_EQUIPO / ".env")


def _imagen_a_base64(imagen_rgb: Image.Image) -> str:
    buffer = BytesIO()
    imagen_rgb.save(buffer, format="JPEG", quality=92)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _extraer_texto_respuesta(contenido_raw) -> str:
    if isinstance(contenido_raw, list):
        partes_texto = []
        for bloque in contenido_raw:
            if isinstance(bloque, dict) and bloque.get("type") == "text":
                texto = bloque.get("text", "")
                if isinstance(texto, str) and texto.strip():
                    partes_texto.append(texto.strip())
        if partes_texto:
            return "\n".join(partes_texto).strip()
    return str(contenido_raw).strip()


def _parsear_json_limpio(texto_respuesta: str) -> tuple[dict, bool]:
    texto_limpio = (
        texto_respuesta.removeprefix("```json")
        .removeprefix("```")
        .removesuffix("```")
        .strip()
    )

    candidatos = [texto_limpio]
    try:
        decodificado = texto_limpio.encode("utf-8").decode("unicode_escape")
        if decodificado not in candidatos:
            candidatos.append(decodificado)
    except Exception:
        pass

    for candidato in candidatos:
        try:
            posible = json.loads(candidato)
            if isinstance(posible, str):
                posible = json.loads(posible)
            if isinstance(posible, dict):
                return posible, True
        except Exception:
            continue

    return {"texto_extraido": texto_respuesta}, False


def leer_imagen(
    ruta_imagen: str | Path,
    modelo: str = "gemini-3.5-flash-lite",
) -> dict:
    """Lee una imagen con PIL.Image y extrae información estructurada usando Gemini."""
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("No se encontró GOOGLE_API_KEY. Revisa tu archivo .env.")

    archivo = Path(ruta_imagen)
    if not archivo.is_absolute():
        archivo = RAIZ_EQUIPO / archivo

    if not archivo.exists():
        return {
            "estado": "error",
            "archivo": str(archivo),
            "error": "El archivo de imagen no existe.",
            "datos": None,
        }

    try:
        with Image.open(archivo) as img:
            imagen_rgb = img.convert("RGB")
            formato = img.format or "desconocido"
            dimensiones = img.size  # (ancho, alto)
    except Exception as exc:
        return {
            "estado": "error",
            "archivo": str(archivo),
            "error": f"No se pudo abrir la imagen con PIL: {exc}",
            "datos": None,
        }

    llm = ChatGoogleGenerativeAI(model=modelo)

    prompt = (
        "Eres un asistente de extracción de datos para el proyecto Ruta Segura. "
        "Analiza esta imagen (por ejemplo, una lista de brigada, croquis o registro de evacuación) "
        "y devuelve ÚNICAMENTE un JSON válido (sin bloques ```json ni texto extra) con esta estructura:\n"
        "{\n"
        '  "resumen_general": "breve descripción de lo que muestra la imagen",\n'
        '  "brigadista_o_encargado": "nombre si aparece o null",\n'
        '  "registros": [\n'
        "    {\n"
        '      "nombre": "nombre o identificador si aparece o null",\n'
        '      "punto_recogida": "punto de recogida si aparece o null",\n'
        '      "destino": "destino si aparece o null",\n'
        '      "condicion": "condición especial (silla de ruedas, adulto mayor, embarazada, niño, ninguna u otra) o null",\n'
        '      "observaciones": "cualquier otro dato relevante o null"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Si algún dato no es legible o no aparece, usa null; no inventes información."
    )

    mensaje = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{_imagen_a_base64(imagen_rgb)}"
                },
            },
        ]
    )

    respuesta = llm.invoke([mensaje])
    texto_respuesta = _extraer_texto_respuesta(respuesta.content)
    datos_estructurados, parseo_ok = _parsear_json_limpio(texto_respuesta)

    return {
        "estado": "ok",
        "archivo": str(archivo),
        "formato_original": formato,
        "dimensiones": {"ancho": dimensiones[0], "alto": dimensiones[1]},
        "json_valido": parseo_ok,
        "datos": datos_estructurados,
    }


if __name__ == "__main__":
    resultado = leer_imagen("imagenes/lista_brigada_conocoto.png")
    print(json.dumps(resultado, indent=2, ensure_ascii=False))