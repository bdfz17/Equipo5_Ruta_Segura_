"""Orquestador de Ruta Segura (Persona 4): create_agent + Gemini + InMemorySaver. Ejercicio académico.

Uso:
    from orquestador.agente import crear_orquestador, consultar
    agente = crear_orquestador()
    print(consultar(agente, "¿Qué llevo en la mochila de emergencia?", thread_id="ciudadano-1"))

Cada thread_id es una conversación distinta con su propia memoria.
Requiere GOOGLE_API_KEY en un archivo .env (o en una variable de entorno).
"""
import os

try:
    from dotenv import find_dotenv, load_dotenv
    load_dotenv(find_dotenv(usecwd=True))
except ImportError:
    pass

from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver

from orquestador.tools import TOOLS


MODELO_LLM = "gemini-3.1-flash-lite"
TEMPERATURE = 0      # respuestas estables en temas de protocolo


def extraer_texto(content):
    """Gemini a veces devuelve el contenido como lista de bloques (texto + firmas de 'thinking'): devuelve solo el texto."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        partes = []
        for b in content:
            if isinstance(b, dict):
                partes.append(b.get("text", ""))
            elif isinstance(b, str):
                partes.append(b)
        return "".join(partes).strip()
    return str(content)


def crear_llm():
    if not os.environ.get("GOOGLE_API_KEY"):
        raise RuntimeError("Falta GOOGLE_API_KEY: ponla en el archivo .env (GOOGLE_API_KEY=tu_clave) y reinicia el kernel.")
    return ChatGoogleGenerativeAI(model=MODELO_LLM, temperature=TEMPERATURE)


def crear_orquestador(llm=None, tools=None, system_prompt=None):
    """Crea el agente con memoria. Por defecto usa el prompt de la Persona 1 (SYSTEM_ORQUESTADOR, en normativa/normativa.py).
    Los parámetros opcionales sirven para pruebas (otro modelo, otras tools, otro prompt)."""
    if system_prompt is None:
        from normativa.normativa import SYSTEM_ORQUESTADOR      # import diferido: crea Chroma y usa la API
        system_prompt = SYSTEM_ORQUESTADOR
    return create_agent(
        model=llm or crear_llm(),
        tools=tools or TOOLS,
        system_prompt=system_prompt,
        checkpointer=InMemorySaver(),
    )


def consultar(agente, mensaje, thread_id="demo", mostrar_tools=True):
    """Envía un mensaje al orquestador dentro de una conversación (thread_id) y devuelve el texto de la respuesta."""
    cfg = {"configurable": {"thread_id": thread_id}}
    resultado = agente.invoke({"messages": [{"role": "user", "content": mensaje}]}, cfg)
    msgs = resultado["messages"]
    # solo las tools de ESTE turno: las que vienen después del último mensaje del usuario
    ultimo = max(i for i, m in enumerate(msgs) if m.type == "human")
    llamadas = [tc for m in msgs[ultimo + 1:] for tc in (getattr(m, "tool_calls", None) or [])]
    if mostrar_tools:
        for tc in llamadas:
            args = str(tc.get("args", {}))
            print(f"   [tool] {tc['name']} {args[:200]}{'...' if len(args) > 200 else ''}")
    return extraer_texto(msgs[-1].content)


def chatear(agente, thread_id="chat-interactivo"):
    """Chat en consola dentro del notebook. Escribe 'salir' para terminar."""
    print("Ruta Segura - Ejercicio académico. Ante una emergencia real, siga las indicaciones oficiales y llame al ECU 911.")
    print("Escribe tu mensaje. Para terminar escribe 'salir'.\n")
    while True:
        mensaje = input("Tú: ").strip()
        if mensaje.lower() in ("salir", "exit", "quit", ""):
            print("Fin de la sesión.")
            break
        print(f"\nTú: {mensaje}")
        print("Asistente:", consultar(agente, mensaje, thread_id), "\n")