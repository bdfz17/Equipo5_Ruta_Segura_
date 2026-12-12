"""Tools del orquestador (Persona 4): envuelven las funciones de las Personas 1, 2 y 3.
Cada tool devuelve TEXTO para el LLM. Aquí se adapta la salida de la Persona 2 a lo que necesitan las rutas.
"""
import json
import re
import unicodedata
from functools import lru_cache

from langchain_core.tools import tool

from orquestador.registro import registrar_evacuado_tool
from rutas.rutas import leer_fichas, ruta_brigada, ruta_evacuacion


def _norm(texto):
    """Minúsculas y sin tildes, para comparar."""
    t = unicodedata.normalize("NFD", str(texto or "").lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn").strip()


# ------------------------------------------------------------------ Normativa (Persona 1)
@tool
def consultar_normativa_tool(pregunta: str) -> str:
    """Responde preguntas sobre el protocolo de evacuación y el plan de brigadas: niveles de alerta, regla principal,
    tiempos, qué llevar en la mochila de emergencia, qué no hacer, vehículos y capacidades, cupos y datos obligatorios.
    Úsala SIEMPRE para reglas, tiempos o protocolos; nunca respondas esto con tu conocimiento."""
    from normativa.normativa import consultar_normativa      # import diferido: crea Chroma y gasta cuota
    r = consultar_normativa(pregunta)
    if r["secciones_citadas"]:
        return f"{r['respuesta']} (Fuente: {', '.join(r['secciones_citadas'])})"
    return r["respuesta"]


# ------------------------------------------------------------------ Lugares (Persona 2)
# Direcciones que no están en las fichas: texto en minúsculas y sin tildes -> (nombre, lat, lon).
# Se cargan desde el notebook; sin ellas, esas direcciones quedan SIN CONFIRMAR.
REFERENCIAS = {}

@lru_cache(None)
def _vectorstore():
    """La base de lugares se abre una sola vez (buscar_lugar la recibe como parámetro)."""
    from Lugares.lugares import obtener_vectorstore_lugares
    return obtener_vectorstore_lugares()


def _linea(nombre, lat, lon):
    return f"- {nombre} | lat={lat} | lon={lon}"


@tool
def buscar_lugar_tool(texto: str) -> str:
    """Convierte una referencia en un punto del mapa (nombre, latitud y longitud): 'Mercado de Conocoto',
    'Capelo, junto a la quebrada', 'Parque La Armenia'. Úsala antes de calcular cualquier ruta.
    Si el resultado es 'SIN CONFIRMAR' o 'NO ENCONTRADO', pregunta al usuario: no uses coordenadas sin confirmar."""
    t = _norm(texto)
    # 0) coordenadas escritas por el usuario (latitud y longitud dentro de Ecuador): ya son el punto
    numeros = [float(n) for n in re.findall(r"-?\d+\.\d+", texto)]
    if len(numeros) == 2 and -5 <= numeros[0] <= 2 and -82 <= numeros[1] <= -75:
        return "Lugar encontrado:\n" + _linea("Coordenadas indicadas por el usuario", *numeros)
    # 1) un punto seguro nombrado completo (si varios coinciden, el nombre más largo)
    nombrados = [f for f in leer_fichas() if _norm(f["nombre"]) in t]
    if nombrados:
        f = max(nombrados, key=lambda x: len(x["nombre"]))
        return "Lugar encontrado:\n" + _linea(f["nombre"], f["lat"], f["lon"])
    # 2) una dirección del escenario de prueba
    for clave, (nombre, lat, lon) in REFERENCIAS.items():
        if clave in t:
            return "Lugar encontrado:\n" + _linea(nombre, lat, lon)
    # 3) búsqueda semántica: solo propone puntos seguros parecidos, nunca ubica al usuario por sí sola
    from Lugares.lugares import buscar_lugar
    r = buscar_lugar(texto, _vectorstore())
    if r["estado"] == "no_encontrado":
        return f"NO ENCONTRADO: no hay un lugar para '{texto}'. Pide al usuario una referencia más precisa."
    cands = "\n".join(_linea(c["nombre"], c["lat"], c["lon"]) for c in r["candidatos"])
    return (f"SIN CONFIRMAR: no reconozco '{texto}' como una ubicación exacta. Estos puntos seguros se parecen:\n{cands}\n"
            "Pregunta al usuario si se refiere a uno de ellos; si no, pide una referencia más precisa.")


# ------------------------------------------------------------------ Imagen (Persona 2)
_CONDICIONES = {"silla de ruedas": r"silla", "adulto mayor": r"adult\w* mayor", "embarazada": r"embaraz",
                "niño": r"\bni[ñn][oa]s?\b", "ninguna": r"ningun"}


def adaptar_registro(r):
    """Registro de leer_imagen (Persona 2) -> {nombre, referencia, personas, condiciones, telefono}."""
    nombre = str(r.get("nombre") or "").strip()
    obs = str(r.get("observaciones") or "")
    # "Familia Cando (3)" -> 3 personas
    m = re.search(r"\((\d+)\)\s*$", nombre)
    if m:
        nombre = nombre[:m.start()].strip()
    else:
        m = re.search(r"(\d+)\s+personas", obs)
    tel = re.search(r"tel[eé]fono:\s*([0-9X][0-9X ]{5,}[0-9X])", obs, re.IGNORECASE)
    # las condiciones pueden venir repartidas entre "condicion" y "observaciones"
    texto = f"{r.get('condicion') or ''} {re.sub(r'tel[eé]fono:.*', '', obs, flags=re.IGNORECASE)}".lower()
    condiciones = [c for c, patron in _CONDICIONES.items() if re.search(patron, texto)]
    if len(condiciones) > 1 and "ninguna" in condiciones:
        condiciones.remove("ninguna")
    return {"nombre": nombre, "referencia": r.get("punto_recogida"), "personas": int(m[1]) if m else 1,
            "condiciones": condiciones, "telefono": tel[1] if tel else None}


@tool
def leer_lista_brigada_tool(ruta_imagen: str) -> str:
    """Lee la imagen de la lista manuscrita de personas a evacuar de una brigada y extrae, por cada fila, el nombre,
    la referencia, cuántas personas cubre, las condiciones y el teléfono, y el vehículo si aparece.
    Recibe la RUTA del archivo de imagen."""
    from multimodal.imagen import leer_imagen
    res = leer_imagen(ruta_imagen)
    if res["estado"] != "ok":
        return f"No pude leer la imagen: {res.get('error')}"
    datos = res.get("datos") or {}
    regs = [adaptar_registro(r) for r in datos.get("registros") or []]
    if not regs:
        return "No pude extraer registros de la imagen. Pide una foto más clara o los datos escritos."
    personas = sum(r["personas"] for r in regs)
    sillas = sum("silla de ruedas" in r["condiciones"] for r in regs)
    vehiculo = re.search(r"camioneta doble cabina|furgoneta adaptada", json.dumps(datos, ensure_ascii=False), re.IGNORECASE)
    notas = [f"Leí {len(regs)} registros ({personas} personas, {sillas} sillas de ruedas).",
             f"Vehículo: {vehiculo[0]}." if vehiculo else "No leí el vehículo: pregúntalo antes de calcular la ruta.",
             "La lectura puede equivocarse en los nombres: pide al usuario que los confirme."]
    sin_tel = [r["nombre"] for r in regs if not r["telefono"]]
    if sin_tel:
        notas.append("Sin teléfono: " + ", ".join(sin_tel) + ". Pregunta si lo tiene (no es obligatorio).")
    notas.append("Siguiente paso: resuelve cada referencia con buscar_lugar_tool y usa ruta_brigada. "
                 "La hora de llegada y el brigadista solo hacen falta para registrar.")
    return "\n".join(notas) + "\nDATOS:\n" + json.dumps(regs, ensure_ascii=False)


# Las 6 tools del orquestador: normativa, lugares, imagen, 2 rutas (Persona 3) y registro
TOOLS = [consultar_normativa_tool, buscar_lugar_tool, leer_lista_brigada_tool,
         ruta_evacuacion, ruta_brigada, registrar_evacuado_tool]