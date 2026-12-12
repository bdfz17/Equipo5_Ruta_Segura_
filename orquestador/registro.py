"""Tool de registro de evacuados (Persona 4) - Ruta Segura. Ejercicio académico.

Uso:
    from orquestador.registro import registrar_evacuado, registrar_evacuado_tool
    registrar_evacuado(datos_dict)          # función pura: devuelve un dict
    registrar_evacuado_tool                 # @tool de LangChain para el orquestador

Sistema de control (02_Plan_Brigadas_Comunitarias, secciones 8 y 9):
  - no registra si falta alguno de los datos obligatorios;
  - no registra si la condición no es válida;
  - no registra si el destino no es un punto seguro conocido;
  - no registra si el destino no tiene cupo para TODAS las personas del registro.
Cada persona evacuada ocupa UNA línea de registro_evacuados.txt con el nombre exacto del destino:
así lo cuenta rutas.rutas.leer_ocupados() para descontar los cupos.
"""
import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path

from langchain.tools import tool, ToolRuntime

from rutas.rutas import REGISTRO, leer_fichas, leer_ocupados, normalizar_condicion

# ---- Datos obligatorios: se leen del contrato que dejó la Persona 1 (sin llamar a la API) ----
_CONTRATO = Path(__file__).resolve().parent.parent / "contratos" / "datos_obligatorios.json"
try:
    _datos_contrato = json.loads(_CONTRATO.read_text(encoding="utf-8"))
    OBLIGATORIOS = list(_datos_contrato["obligatorios"])
except (OSError, KeyError, json.JSONDecodeError):
    # respaldo: sección 8 del plan de brigadas
    OBLIGATORIOS = ["nombre", "punto_recogida", "condicion", "destino", "hora_llegada", "brigadista"]
OPCIONALES = ["telefono", "direccion_o_referencia"]


# Valores de relleno que un LLM suele inventar cuando le falta un dato. Cuentan como dato FALTANTE.
_RELLENO = {"pendiente", "por definir", "por confirmar", "sin dato", "sin datos", "sin especificar", "no se",
            "no sabe", "no indicado", "no indicada", "no proporcionado", "no proporcionada", "desconocido",
            "desconocida", "falta", "faltante", "n/a", "na", "no aplica", "tbd", "null", "none", "nan", "-", "--"}
_HORA = re.compile(r"^([01]?\d|2[0-3]):[0-5]\d$")


def _normalizar(valor):
    t = unicodedata.normalize("NFD", str(valor).lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = re.sub(r"[()\[\]{}<>.:;,?!\"'*_]", " ", t)
    return " ".join(t.split())


def _vacio(valor):
    """Vacío, en blanco o con un valor de relleno como '(pendiente)'."""
    return valor is None or _normalizar(valor) in ("",) + tuple(_RELLENO)


def _limpio(valor):
    """Una sola línea y sin el separador '|', para no romper el formato del archivo."""
    return " ".join(str(valor).replace("|", "/").split())


def _rechazo(mensaje, faltantes=None):
    return {"ok": False, "faltantes": faltantes or [], "mensaje": mensaje}


def registrar_evacuado(datos, personas=1, ruta=None, ocupados=None):
    """Valida y registra a una persona o grupo evacuado. Si falla una validación no escribe nada.

    datos:     dict con los obligatorios (nombre, punto_recogida, condicion, destino, hora_llegada, brigadista)
               y, opcionales, telefono y direccion_o_referencia.
    personas:  cuántas personas cubre el registro (la Familia Cando = 3). Ocupa ese número de cupos.
    ruta:      archivo de registro (por defecto registro_evacuados.txt; cámbialo para pruebas).
    ocupados:  {destino: usados}; por defecto se leen del archivo de registro.
    Devuelve {"ok": bool, "faltantes": [str], "mensaje": str, ...}.
    """
    ruta = Path(ruta or REGISTRO)
    datos = datos or {}
    try:
        personas = int(personas)
    except (TypeError, ValueError):
        return _rechazo(f"El número de personas no es válido: '{personas}'.")
    if personas < 1:
        return _rechazo("El número de personas debe ser al menos 1.")

    # 1) Datos obligatorios
    faltantes = [c for c in OBLIGATORIOS if _vacio(datos.get(c))]
    if faltantes:
        return _rechazo("Faltan datos obligatorios: " + ", ".join(faltantes) + ". No registro hasta tenerlos.", faltantes)

    # 1b) La hora de llegada debe tener formato HH:MM
    hora = str(datos["hora_llegada"]).strip()
    if not _HORA.match(hora):
        return _rechazo(f"La hora de llegada '{hora}' no es válida: usa el formato HH:MM (por ejemplo 08:15).")
    datos = {**datos, "hora_llegada": hora}

    # 2) Condición válida (acepta variantes como "adulta mayor")
    condicion = normalizar_condicion(datos["condicion"])
    if condicion is None:
        return _rechazo(f"Condición no válida: '{datos['condicion']}'. "
                        "Use: silla de ruedas, adulto mayor, embarazada, niño o ninguna.")

    # 3) El destino debe ser un punto seguro de las fichas
    buscado = str(datos["destino"]).strip().lower()
    destino = next((f for f in leer_fichas() if f["nombre"].lower() == buscado), None)
    if destino is None:
        return _rechazo(f"El destino '{datos['destino']}' no es un punto seguro conocido.")

    # 4) Cupo para todas las personas del registro (plan de brigadas, sección 9)
    usados = (leer_ocupados(ruta) if ocupados is None else ocupados).get(destino["nombre"], 0)
    libre = destino["capacidad"] - usados
    if libre < personas:
        return _rechazo(f"{destino['nombre']} no tiene cupo para {personas} persona(s) (libres: {max(libre, 0)}). "
                        "No registro ahí; use el siguiente punto seguro más cercano.")

    # 5) Todo en orden: una línea por persona, con el nombre EXACTO del destino
    ahora = datetime.now().strftime("%Y-%m-%d %H:%M")
    # ID único y consecutivo, como en la práctica 6
    previas = sum(1 for l in ruta.read_text(encoding="utf-8").splitlines() if l.strip()) if ruta.exists() else 0
    ids = [f"EVA-{previas + i:04d}" for i in range(1, personas + 1)]
    lineas = []
    for i in range(1, personas + 1):
        nombre = _limpio(datos["nombre"]) + (f" ({i}/{personas})" if personas > 1 else "")
        campos = [ids[i - 1],
                  ahora,
                  f"nombre={nombre}",
                  f"recogida={_limpio(datos['punto_recogida'])}",
                  f"condicion={condicion}",
                  f"destino={destino['nombre']}",
                  f"llegada={_limpio(datos['hora_llegada'])}",
                  f"brigadista={_limpio(datos['brigadista'])}"]
        for c in OPCIONALES:
            if not _vacio(datos.get(c)):
                campos.append(f"{c}={_limpio(datos[c])}")
        lineas.append(" | ".join(campos))

    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "a", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")

    return {"ok": True, "faltantes": [], "mensaje": f"Registrado: {personas} persona(s) en {destino['nombre']} (ID {', '.join(ids)}).",
            "ids": ids,
            "destino": destino["nombre"], "personas": personas, "cupo_restante": libre - personas}


def texto_registro(res):
    """Texto que ve el LLM. Si falta algo, dice exactamente qué pedir al usuario."""
    if res["ok"]:
        return f"{res['mensaje']} Cupo restante en el destino: {res['cupo_restante']}."
    if res["faltantes"]:
        return ("NO REGISTRADO. Faltan datos obligatorios: " + ", ".join(res["faltantes"])
                + ". Pídeselos al usuario. No los rellenes con 'pendiente' ni con valores inventados.")
    return "NO REGISTRADO. " + res["mensaje"]


def _hora_dicha(hora, mensajes):
    """True si la hora aparece en algún mensaje escrito por el usuario (8:15, 08:15, 8h15 o 8.15)."""
    if not _HORA.match(hora):
        return True  # el formato lo rechaza registrar_evacuado
    h, m = hora.split(":")
    patron = re.compile(rf"(?<!\d)0?{int(h)}\s*[:h.]\s*{m}(?!\d)")
    return any(patron.search(str(msg.content)) for msg in mensajes if msg.type == "human")


@tool
def registrar_evacuado_tool(nombre: str = "", punto_recogida: str = "", condicion: str = "",
                            destino: str = "", hora_llegada: str = "", brigadista: str = "",
                            personas: int = 1, telefono: str = "", direccion_o_referencia: str = "",
                            runtime: ToolRuntime = None) -> str:
    """Registra a una persona evacuada (o a un grupo) en registro_evacuados.txt y descuenta el cupo del destino.
    Requiere TODOS estos datos: nombre, punto_recogida, condicion (silla de ruedas, adulto mayor, embarazada,
    niño o ninguna), destino (nombre de un punto seguro), hora_llegada (HH:MM) y brigadista (nombre del jefe de brigada).
    'personas' es cuántas personas cubre el registro (1 por defecto). telefono y direccion_o_referencia son opcionales.
    Si NO tienes un dato obligatorio, déjalo vacío: NUNCA lo rellenes con 'pendiente', 'N/A' ni valores inventados.
    Si falta alguno, NO registra y devuelve qué datos faltan: pídeselos al usuario."""
    datos = {"nombre": nombre, "punto_recogida": punto_recogida, "condicion": condicion, "destino": destino,
             "hora_llegada": hora_llegada, "brigadista": brigadista, "telefono": telefono,
             "direccion_o_referencia": direccion_o_referencia}
    # La hora no la puede inventar el modelo: tiene que haberla escrito el usuario
    hora = str(hora_llegada).strip()
    if runtime is not None and not _vacio(hora) and not _hora_dicha(hora, runtime.state["messages"]):
        return (f"NO REGISTRADO. La hora '{hora}' no la escribió el usuario. "
                "Pregúntale la hora de llegada en formato HH:MM. No la inventes.")
    return texto_registro(registrar_evacuado(datos, personas=personas))