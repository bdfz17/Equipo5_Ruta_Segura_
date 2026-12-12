"""Agente de Rutas (Persona 3) — Ruta Segura. Ejercicio académico: no reemplaza a los canales oficiales.

Uso:  from rutas.rutas import ruta_evacuacion, ruta_brigada      # @tool de LangChain
      from rutas.rutas import calcular_evacuacion, calcular_brigada  # funciones puras (devuelven dict)
No usa API de Gemini: solo osmnx / networkx / shapely / geopandas sobre los grafos incluidos.
"""
import itertools, re, time
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import shapely
from pyproj import Transformer
from shapely.geometry import LineString, Point

try:
    RAIZ = Path(__file__).resolve().parent.parent      # como módulo: rutas/rutas.py
except NameError:
    RAIZ = Path(".").resolve()                          # en el notebook
DATOS = RAIZ / "datos_mapa"
SALIDAS = RAIZ / "salidas"
REGISTRO = RAIZ / "registro_evacuados.txt"

# ---- Parámetros del protocolo (01_Protocolo 5-6, 02_Plan 2-6) ----
V_PIE, V_PIE_MR = 4.0, 2.0              # km/h; 2 km/h con movilidad reducida acompañada
LIMITE_PIE_MIN = 30                     # la evacuación a pie debe completarse en menos de 30 min
UMBRAL_VEHICULO_M = 1000                # silla de ruedas a más de 1 km -> vehículo de brigada
V_VALLE, V_AUTOPISTA = 25.0, 40.0       # km/h en vehículo
ABORDAJE, ABORDAJE_SILLA = 5, 10        # minutos por recogida
SNAP_MAX_M = 600                        # un punto a más de esto del grafo se considera fuera de cobertura
# Una silla ocupa 2 lugares. La furgoneta con 2 sillas admite 3 sentadas (02_Plan 2), por eso va aparte.
VEHICULOS = {"camioneta doble cabina": {"lugares": 4, "max_sillas": 1},
             "furgoneta adaptada": {"lugares": 6, "max_sillas": 2}}
CONDICIONES = ["silla de ruedas", "adulto mayor", "embarazada", "niño", "ninguna"]
AVISO = "Ejercicio académico: no reemplaza a los canales oficiales. Ante una emergencia real, siga al ECU 911."

_a_m = Transformer.from_crs(4326, 32717, always_xy=True).transform   # lon,lat -> metros (UTM 17S)


# ------------------------------------------------------------------ datos
def leer_fichas(ruta=None):
    fichas = []
    for bloque in Path(ruta or DATOS / "fichas_puntos_seguros.txt").read_text(encoding="utf-8").split("---\n")[1:]:
        c = dict(l.split(": ", 1) for l in bloque.strip().splitlines() if ": " in l)
        if "LATITUD" in c:
            fichas.append({"id": c["ID"], "nombre": c["Nombre"], "lat": float(c["LATITUD"]), "lon": float(c["LONGITUD"]),
                           "capacidad": int(c["Capacidad (personas)"])})
    return fichas


@lru_cache(None)
def zona_amenaza():
    """Solo el volcán del escenario (nam == 'Cotopaxi'). Las zonas del Guagua Pichincha y del Atacazo se descartan:
    por ejemplo, el Parque La Carolina cae dentro de lahares secundarios del Guagua Pichincha y no es una amenaza de este escenario."""
    z = gpd.read_file(DATOS / "zonas_amenaza_volcanica.geojson")
    zc = z[z["nam"] == "Cotopaxi"].geometry.union_all()
    shapely.prepare(zc)
    return zc


@lru_cache(None)
def _zona_m():
    return shapely.ops.transform(_a_m, zona_amenaza())


def _geom_arista(G, u, v, d):
    g = d.get("geometry")
    return g if g is not None else LineString([(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])])


class Red:
    """Grafo completo, grafo sin aristas que tocan la zona (G_seguro) y su componente principal (G_main)."""
    def __init__(self, modo):
        self.modo = modo
        self.G_full = ox.load_graphml(DATOS / f"grafo_chillos_{modo}.graphml")
        zona = zona_amenaza()
        aristas = list(self.G_full.edges(keys=True, data=True))
        geoms = np.array([_geom_arista(self.G_full, u, v, d) for u, v, _, d in aristas], dtype=object)
        bloq = shapely.intersects(geoms, zona)
        self.n_bloqueadas = int(bloq.sum())
        self.n_aristas = len(aristas)
        self.G_seguro = self.G_full.copy()
        self.G_seguro.remove_edges_from([(u, v, k) for (u, v, k, _), b in zip(aristas, bloq) if b])
        comp = max(nx.strongly_connected_components(self.G_seguro), key=len)
        self.G_main = self.G_seguro.subgraph(comp).copy()

    def snap(self, G, lat, lon):
        n = ox.distance.nearest_nodes(G, X=lon, Y=lat)
        d = ox.distance.great_circle(lat, lon, G.nodes[n]["y"], G.nodes[n]["x"])
        return n, float(d)


@lru_cache(None)
def red(modo):
    return Red(modo)


# ------------------------------------------------------------------ utilidades de ruta
def _arista(G, u, v):
    return min(G[u][v].values(), key=lambda d: d.get("length", 0))


def coords_ruta(G, path):
    """[(lat, lon)] siguiendo la geometría real de cada calle."""
    out = []
    for u, v in zip(path[:-1], path[1:]):
        g = _arista(G, u, v).get("geometry")
        pts = list(g.coords) if g is not None else [(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])]
        xu, yu = G.nodes[u]["x"], G.nodes[u]["y"]
        if (pts[0][0] - xu) ** 2 + (pts[0][1] - yu) ** 2 > (pts[-1][0] - xu) ** 2 + (pts[-1][1] - yu) ** 2:
            pts.reverse()
        out += [(y, x) for x, y in pts]
    if not out and path:
        out = [(G.nodes[path[0]]["y"], G.nodes[path[0]]["x"])]
    return out


def cruza_zona(coords):
    return len(coords) > 1 and bool(shapely.intersects(LineString([(lo, la) for la, lo in coords]), zona_amenaza()))


def _vel_arista(d):
    nombre = d.get("name")
    nombre = " ".join(nombre) if isinstance(nombre, list) else str(nombre or "")
    return V_AUTOPISTA if "rumi" in nombre.lower() and "autopista" in nombre.lower() else V_VALLE


def tiempo_vehiculo(G, path):
    """(km, minutos) con 25 km/h en el valle y 40 km/h en la Autopista General Rumiñahui."""
    m = mins = 0.0
    for u, v in zip(path[:-1], path[1:]):
        d = _arista(G, u, v)
        m += d["length"]
        mins += d["length"] / 1000 / _vel_arista(d) * 60
    return m / 1000, mins


def _largo(G, path):
    return sum(_arista(G, u, v)["length"] for u, v in zip(path[:-1], path[1:]))


def dentro_zona(lat, lon):
    return bool(shapely.contains_xy(zona_amenaza(), lon, lat))


def dist_zona_m(lat, lon):
    return float(_zona_m().distance(Point(*_a_m(lon, lat))))


def normalizar_condicion(valor):
    if not valor:
        return None
    v = str(valor).lower()
    if "silla" in v: return "silla de ruedas"
    if "adult" in v and "mayor" in v: return "adulto mayor"
    if "embaraz" in v: return "embarazada"
    if re.search(r"\bni[ñn][oa]s?\b|\bmenor\b|\bbeb[eé]\b", v): return "niño"
    if "ningun" in v: return "ninguna"
    return None


def leer_ocupados(ruta=None):
    """Cupos usados por destino, contando cada línea de registro_evacuados.txt que nombra un punto seguro.
    Contrato con la Persona 4: una línea por persona evacuada que contenga el nombre del destino."""
    ruta = Path(ruta or REGISTRO)
    ocup = {}
    if ruta.exists():
        for linea in ruta.read_text(encoding="utf-8").splitlines():
            for f in leer_fichas():
                if f["nombre"].lower() in linea.lower():
                    ocup[f["nombre"]] = ocup.get(f["nombre"], 0) + 1
    return ocup


def _destinos(r, ocupados, minimo=1):
    """Puntos seguros dentro de la cobertura del grafo, alcanzables sin cruzar la zona y con cupo >= minimo."""
    ocupados = ocupados or {}
    out, sin_cupo = [], []
    for f in leer_fichas():
        if dentro_zona(f["lat"], f["lon"]):
            continue
        n, dsnap = r.snap(r.G_main, f["lat"], f["lon"])
        if dsnap > SNAP_MAX_M:
            continue
        libre = f["capacidad"] - ocupados.get(f["nombre"], 0)
        (out if libre >= minimo else sin_cupo).append({**f, "nodo": n, "cupo": libre})
    return out, sin_cupo


# ------------------------------------------------------------------ Problema 1: ciudadano
def calcular_evacuacion(origen, a_pie=None, movilidad_reducida=False, ocupados=None, personas=1):
    """Dijkstra multidestino sobre el grafo sin zonas de amenaza. Devuelve un dict; nunca lanza por datos faltantes."""
    if not isinstance(origen, dict) or origen.get("lat") is None or origen.get("lon") is None:
        return {"estado": "faltan_datos", "faltantes": ["origen (lat y lon; resuélvelo con el agente de Lugares)"]}
    lat, lon = float(origen["lat"]), float(origen["lon"])
    ocupados = leer_ocupados() if ocupados is None else ocupados
    r = red("walk")
    n0, d0 = r.snap(r.G_full, lat, lon)
    if d0 > SNAP_MAX_M:
        return {"estado": "fuera_de_cobertura", "mensaje": f"El origen está a {d0:.0f} m de la red de calles cargada (Valle de los Chillos)."}
    destinos, sin_cupo = _destinos(r, ocupados, minimo=max(1, int(personas)))
    if not destinos:
        return {"estado": "sin_cupo", "mensaje": "Ningún punto seguro tiene cupo. Comunícate con el ECU 911.", "sin_cupo": [d["nombre"] for d in sin_cupo]}

    # 1) Si el origen está dentro de la zona, primero hay que salir de ella (sobre el grafo completo)
    adentro = dentro_zona(lat, lon)
    tramo_salida, inicio = [], None
    if adentro:
        dist, paths = nx.single_source_dijkstra(r.G_full, n0, weight="length", cutoff=8000)
        cand = [n for n in dist if n in r.G_main]
        if not cand:
            return {"estado": "sin_salida", "mensaje": "No encuentro una salida de la zona de amenaza en la red cargada. Comunícate con el ECU 911."}
        inicio = min(cand, key=dist.get)
        tramo_salida = paths[inicio]
    else:
        inicio, _ = r.snap(r.G_main, lat, lon)
    salida_m = _largo(r.G_full, tramo_salida) if tramo_salida else 0.0

    # 2) Dijkstra multidestino sobre el grafo sin zonas
    t = time.perf_counter()
    dist, paths = nx.single_source_dijkstra(r.G_main, inicio, weight="length")
    alcanzables = [d for d in destinos if d["nodo"] in dist]
    if not alcanzables:
        return {"estado": "sin_ruta", "mensaje": "Ningún punto seguro es alcanzable sin cruzar la zona de amenaza. Comunícate con el ECU 911."}
    elegido = min(alcanzables, key=lambda d: dist[d["nodo"]])
    t_seguro = time.perf_counter() - t
    path_seg = paths[elegido["nodo"]]
    coords_seg = coords_ruta(r.G_full, tramo_salida) + coords_ruta(r.G_main, path_seg)
    dist_m = salida_m + dist[elegido["nodo"]]
    ranking = sorted(({"nombre": d["nombre"], "km": round((salida_m + dist[d["nodo"]]) / 1000, 2), "cupo": d["cupo"]} for d in alcanzables), key=lambda x: x["km"])[:3]

    # 3) Comparación: misma consulta sobre el grafo completo (ignora las zonas)
    t = time.perf_counter()
    dist_f, paths_f = nx.single_source_dijkstra(r.G_full, n0, weight="length")
    todos, _ = _destinos(r, ocupados, minimo=max(1, int(personas)))
    f_ok = [d for d in todos if d["nodo"] in dist_f]
    comp = None
    if f_ok:
        ef = min(f_ok, key=lambda d: dist_f[d["nodo"]])
        cf = coords_ruta(r.G_full, paths_f[ef["nodo"]])
        comp = {"destino": ef["nombre"], "km": round(dist_f[ef["nodo"]] / 1000, 2), "cruza_zona": cruza_zona(cf), "coords": cf,
                "segundos_calculo": round(time.perf_counter() - t, 3)}

    mr = bool(movilidad_reducida)
    v = V_PIE_MR if mr else V_PIE
    minutos = dist_m / 1000 / v * 60
    res = {
        "estado": "ok", "aviso": AVISO,
        "origen": {"lat": lat, "lon": lon, "nombre": origen.get("nombre"), "dentro_zona": adentro},
        "destino": {k: elegido[k] for k in ("id", "nombre", "lat", "lon", "capacidad", "cupo")},
        "distancia_km": round(dist_m / 1000, 2), "tramo_salida_m": round(salida_m),
        "minutos_a_pie": round(minutos, 1), "velocidad_kmh": v,
        "cumple_30_min": minutos < LIMITE_PIE_MIN,
        "movilidad_reducida": mr,
        "usar_vehiculo_brigada": bool(mr and dist_m > UMBRAL_VEHICULO_M),
        "alternativas": ranking, "coords": coords_seg, "coords_salida": coords_ruta(r.G_full, tramo_salida),
        "comparacion": comp, "segundos_calculo": round(t_seguro, 3),
        "aristas_bloqueadas": r.n_bloqueadas, "aristas_total": r.n_aristas,
        "advertencias": [],
    }
    if a_pie is False and not mr:
        res["advertencias"].append("Protocolo 6: la población evacúa a pie; solo brigadas y vehículos autorizados circulan.")
    if res["usar_vehiculo_brigada"]:
        rd = red("drive")
        a, _ = rd.snap(rd.G_main, lat, lon) if not adentro else rd.snap(rd.G_main, *(coords_seg[0]))
        b, _ = rd.snap(rd.G_main, elegido["lat"], elegido["lon"])
        try:
            p = nx.shortest_path(rd.G_main, a, b, weight="length")
            km, mins = tiempo_vehiculo(rd.G_main, p)
            res["vehiculo"] = {"km": round(km, 2), "minutos": round(mins + ABORDAJE_SILLA, 1), "coords": coords_ruta(rd.G_main, p)}
        except nx.NetworkXNoPath:
            res["advertencias"].append("No encontré ruta en vehículo sin cruzar la zona; coordina con la brigada.")
    if adentro:
        res["instruccion_inicial"] = f"Estás dentro de la zona de amenaza: lo primero es salir de ella ({salida_m:.0f} m)."
    return res


# ------------------------------------------------------------------ Problema 2: brigada
def _veh(nombre):
    n = str(nombre or "").lower()
    for k in VEHICULOS:
        if k == n or n.split()[0] in k.split()[:1]:
            return k
    return None


def cabe(veh, sentadas, sillas):
    v = VEHICULOS[veh]
    if sillas > v["max_sillas"]:
        return False
    if veh == "furgoneta adaptada" and sillas == 2:
        return sentadas <= 3
    return sentadas + 2 * sillas <= v["lugares"]


def _unidad(p):
    cond = p.get("condicion")
    conds = cond if isinstance(cond, list) else [cond]
    silla = any(normalizar_condicion(c) == "silla de ruedas" for c in conds)
    n = max(1, int(p.get("personas") or 1))
    return {**p, "personas": n, "silla": silla, "sillas": 1 if silla else 0, "sentadas": n - 1 if silla else n}


def _validar_brigada(personas, vehiculo):
    faltan = []
    if not _veh(vehiculo):
        faltan.append("vehiculo (camioneta doble cabina o furgoneta adaptada)")
    if not personas:
        faltan.append("personas a recoger")
    for p in personas or []:
        etiqueta = p.get("nombre") or "persona sin nombre"
        for c in ("nombre", "lat", "lon"):
            if p.get(c) in (None, ""):
                faltan.append(f"{c} de {etiqueta}")
        conds = p.get("condicion") if isinstance(p.get("condicion"), list) else [p.get("condicion")]
        if any(c and not normalizar_condicion(c) for c in conds):
            faltan.append(f"condición válida de {etiqueta} ({', '.join(CONDICIONES)})")
    return faltan


def _empacar(unidades, veh):
    """Sillas primero, luego las más cercanas a la zona (proxy del cauce, 02_Plan 4). Primer ajuste en ese orden."""
    pendientes = sorted(unidades, key=lambda u: (not u["silla"], u["dist_zona_m"]))
    viajes = []
    while pendientes:
        viaje, s, c = [], 0, 0
        for u in list(pendientes):
            if cabe(veh, s + u["sentadas"], c + u["sillas"]):
                viaje.append(u); s += u["sentadas"]; c += u["sillas"]; pendientes.remove(u)
        if not viaje:                       # una parada que no cabe sola: se parte en personas sueltas
            u = pendientes.pop(0)
            partes = [{**u, "nombre": f"{u['nombre']} ({i + 1}/{u['personas']})", "personas": 1,
                       "silla": u["silla"] and i == 0, "sillas": 1 if (u["silla"] and i == 0) else 0,
                       "sentadas": 0 if (u["silla"] and i == 0) else 1} for i in range(u["personas"])]
            pendientes = partes + pendientes
            continue
        viajes.append(viaje)
    return viajes


def _orden(G, base, paradas, dests):
    """Orden de recogida. Costo = base -> paradas -> destino más cercano a la última -> base.
    Devuelve (fuerza bruta, vecino más cercano) con costos y tiempos de cálculo."""
    fuentes = {base: nx.single_source_dijkstra(G, base, weight="length")}
    for p in paradas:
        fuentes[p["nodo"]] = nx.single_source_dijkstra(G, p["nodo"], weight="length")
    for d in dests:
        fuentes[d["nodo"]] = nx.single_source_dijkstra(G, d["nodo"], weight="length")
    D = lambda a, b: fuentes[a][0].get(b, float("inf"))

    def costo(orden):
        c, actual = 0.0, base
        for p in orden:
            c += D(actual, p["nodo"]); actual = p["nodo"]
        d = min(dests, key=lambda x: D(actual, x["nodo"]))
        return c + D(actual, d["nodo"]) + D(d["nodo"], base), d

    t = time.perf_counter()
    mejor = min(itertools.permutations(paradas), key=lambda o: costo(o)[0])
    t_bf = time.perf_counter() - t
    t = time.perf_counter()
    resto, actual, nn = list(paradas), base, []
    while resto:
        p = min(resto, key=lambda x: D(actual, x["nodo"])); nn.append(p); resto.remove(p); actual = p["nodo"]
    t_nn = time.perf_counter() - t
    (c_bf, d_bf), (c_nn, _) = costo(mejor), costo(nn)
    return list(mejor), d_bf, fuentes, {"fuerza_bruta_km": round(c_bf / 1000, 2), "vecino_mas_cercano_km": round(c_nn / 1000, 2),
                                         "segundos_fuerza_bruta": round(t_bf, 4), "segundos_vecino": round(t_nn, 4),
                                         "permutaciones": len(list(itertools.permutations(range(len(paradas)))))}


def calcular_brigada(personas, vehiculo, ocupados=None):
    """TSP con capacidad desde el Parque La Armenia, varios viajes, sillas primero. Devuelve un dict."""
    faltan = _validar_brigada(personas, vehiculo)
    if faltan:
        return {"estado": "faltan_datos", "faltantes": faltan}
    veh = _veh(vehiculo)
    ocupados = dict(leer_ocupados() if ocupados is None else ocupados)
    r = red("drive")
    G = r.G_main
    base_f = next(f for f in leer_fichas() if "armenia" in f["nombre"].lower())
    base, _ = r.snap(G, base_f["lat"], base_f["lon"])

    unidades, advertencias = [], []
    for p in personas:
        u = _unidad(p)
        n, d = r.snap(G, float(u["lat"]), float(u["lon"]))
        if d > SNAP_MAX_M:
            return {"estado": "fuera_de_cobertura", "mensaje": f"{u['nombre']} está a {d:.0f} m de la red de calles cargada."}
        adentro = dentro_zona(float(u["lat"]), float(u["lon"]))
        if adentro:
            advertencias.append(f"{u['nombre']} está dentro de la zona de amenaza: se recoge en el punto accesible más cercano ({d:.0f} m).")
        u.update(nodo=n, snap_m=round(d), dentro_zona=adentro, dist_zona_m=dist_zona_m(float(u["lat"]), float(u["lon"])))
        unidades.append(u)

    viajes_pre = _empacar(unidades, veh)
    viajes = []
    for i, grupo in enumerate(viajes_pre, 1):
        gente = sum(u["personas"] for u in grupo)
        dests, _ = _destinos(r, ocupados, minimo=gente)
        if not dests:
            return {"estado": "sin_cupo", "mensaje": "Ningún punto seguro tiene cupo para este viaje. Comunícate con el ECU 911.",
                    "viajes": viajes}
        orden, dest, fuentes, comp = _orden(G, base, grupo, dests)
        path, actual = [], base
        for p in orden:
            path += fuentes[actual][1][p["nodo"]][:-1]; actual = p["nodo"]
        path += fuentes[actual][1][dest["nodo"]][:-1] + fuentes[dest["nodo"]][1][base]
        ida = path[: len(path) - len(fuentes[dest["nodo"]][1][base]) + 1]
        km, mins = tiempo_vehiculo(G, path)
        abordaje = sum(ABORDAJE_SILLA if u["silla"] else ABORDAJE for u in orden)
        ocupados[dest["nombre"]] = ocupados.get(dest["nombre"], 0) + gente
        s, c = sum(u["sentadas"] for u in grupo), sum(u["sillas"] for u in grupo)
        viajes.append({
            "numero": i,
            "paradas": [{"orden": k, "nombre": u["nombre"], "personas": u["personas"], "condicion": u.get("condicion"),
                         "lat": float(u["lat"]), "lon": float(u["lon"]), "dentro_zona": u["dentro_zona"]} for k, u in enumerate(orden, 1)],
            "ocupacion": {"sentadas": s, "sillas": c, "lugares_usados": s + 2 * c, "lugares_total": VEHICULOS[veh]["lugares"], "personas": gente},
            "destino": {k: dest[k] for k in ("id", "nombre", "lat", "lon")}, "cupo_restante": dest["capacidad"] - ocupados[dest["nombre"]],
            "km": round(km, 2), "minutos_conduccion": round(mins, 1), "minutos_abordaje": abordaje,
            "minutos_total": round(mins + abordaje, 1), "comparacion": comp, "coords": coords_ruta(G, path),
        })
    return {"estado": "ok", "aviso": AVISO, "vehiculo": veh, "base": {"nombre": base_f["nombre"], "lat": base_f["lat"], "lon": base_f["lon"]},
            "total_personas": sum(u["personas"] for u in unidades), "total_sillas": sum(u["sillas"] for u in unidades),
            "total_viajes": len(viajes), "viajes": viajes, "advertencias": advertencias,
            "aristas_bloqueadas": r.n_bloqueadas, "aristas_total": r.n_aristas}


# ------------------------------------------------------------------ texto y @tool
def texto_evacuacion(res):
    if res["estado"] == "faltan_datos":
        return "Faltan datos: " + ", ".join(res["faltantes"]) + ". No calculo la ruta sin ellos."
    if res["estado"] != "ok":
        return res.get("mensaje", "No pude calcular la ruta. Comunícate con el ECU 911.")
    d = res["destino"]
    L = [AVISO, ""]
    if res.get("instruccion_inicial"):
        L.append(res["instruccion_inicial"])
    L.append("No cruces ríos, quebradas ni puentes sobre cauces (protocolo, regla principal).")
    L.append(f"Punto seguro más cercano con cupo: {d['nombre']} (cupo {d['cupo']}), a {res['distancia_km']} km por una ruta que evita la zona de amenaza.")
    L.append(f"A pie ({res['velocidad_kmh']:g} km/h): {res['minutos_a_pie']} min; "
             + ("cumple el límite de 30 min." if res["cumple_30_min"] else "NO cumple el límite de 30 min: pide apoyo de la brigada."))
    if res["usar_vehiculo_brigada"]:
        v = res.get("vehiculo")
        L.append("El punto está a más de 1 km y hay una persona en silla de ruedas: el protocolo indica evacuar en vehículo de brigada"
                 + (f" ({v['km']} km, unos {v['minutos']} min con abordaje)." if v else "."))
    c = res.get("comparacion")
    if c:
        L.append(f"Comparación: sobre el grafo completo la ruta mide {c['km']} km a {c['destino']} y "
                 + ("CRUZA la zona de amenaza." if c["cruza_zona"] else "no cruza la zona."))
    L += res["advertencias"]
    if res.get("mapa"):
        L.append(f"Mapa: {res['mapa']}")
    return "\n".join(L)


def texto_brigada(res):
    if res["estado"] == "faltan_datos":
        return "Faltan datos: " + "; ".join(res["faltantes"]) + ". No calculo la ruta sin ellos."
    if res["estado"] != "ok":
        return res.get("mensaje", "No pude calcular la ruta. Comunícate con el ECU 911.")
    L = [AVISO, "", f"{res['total_personas']} personas, {res['total_sillas']} sillas de ruedas, {res['vehiculo']}: {res['total_viajes']} viaje(s) desde {res['base']['nombre']}."]
    for v in res["viajes"]:
        o = v["ocupacion"]
        L.append(f"Viaje {v['numero']}: {res['base']['nombre']} → " + " → ".join(p["nombre"] for p in v["paradas"]) + f" → {v['destino']['nombre']} → base. "
                 f"Ocupación {o['lugares_usados']}/{o['lugares_total']} lugares ({o['personas']} personas, {o['sillas']} sillas). "
                 f"{v['km']} km, {v['minutos_total']} min (incluye abordaje).")
    L += res["advertencias"]
    if res.get("mapa"):
        L.append(f"Mapa: {res['mapa']}")
    return "\n".join(L)


try:
    from langchain_core.tools import tool
except ImportError:           # permite probar las funciones sin LangChain
    tool = lambda f: f

ULTIMO = {}


@tool
def ruta_evacuacion(origen: dict, a_pie: bool = True, movilidad_reducida: bool = False) -> str:
    """Ruta más corta al punto seguro con cupo más cercano, sin cruzar zonas de amenaza.
    origen: {"lat": float, "lon": float, "nombre": str} (resuelto antes con el agente de Lugares)."""
    from rutas.mapa import mapa_evacuacion
    res = calcular_evacuacion(origen, a_pie, movilidad_reducida)
    if res["estado"] == "ok":
        res["mapa"] = mapa_evacuacion(res, SALIDAS / "mapa_evacuacion.html")
    ULTIMO["evacuacion"] = res
    return texto_evacuacion(res)


@tool
def ruta_brigada(personas: list[dict], vehiculo: str) -> str:
    """Ruta de recogida de la brigada, con varios viajes si no caben. Sillas de ruedas primero.
    personas: [{"nombre": ..., "lat": ..., "lon": ..., "condicion": "silla de ruedas", "personas": 1}, ...]
    vehiculo: "camioneta doble cabina" o "furgoneta adaptada"."""
    from rutas.mapa import mapa_brigada
    res = calcular_brigada(personas, vehiculo)
    if res["estado"] == "ok":
        res["mapa"] = mapa_brigada(res, SALIDAS / "mapa_brigada.html")
    ULTIMO["brigada"] = res
    return texto_brigada(res)
