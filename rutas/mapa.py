"""Mapas folium de Ruta Segura (Persona 3). Ejercicio académico."""
from pathlib import Path
import folium
import geopandas as gpd

from rutas.rutas import AVISO, DATOS, leer_fichas

BANNER = ("<div style='position:fixed;top:10px;left:50px;right:50px;z-index:9999;background:#fff3cd;border:2px solid #b45309;"
          "padding:6px 10px;font:600 13px sans-serif;text-align:center'>⚠️ " + AVISO + "</div>")


def _num(i, color):
    return folium.DivIcon(html=f"<div style='background:{color};color:white;border-radius:50%;width:26px;height:26px;line-height:26px;"
                               f"text-align:center;font-weight:bold;border:2px solid white'>{i}</div>", icon_size=(26, 26), icon_anchor=(13, 13))


def _base(centro):
    m = folium.Map(location=centro, zoom_start=13, tiles="OpenStreetMap")
    m.get_root().html.add_child(folium.Element(BANNER))
    z = gpd.read_file(DATOS / "zonas_amenaza_volcanica.geojson")
    z = z[z["nam"] == "Cotopaxi"]
    folium.GeoJson(z[["taz", "nam", "geometry"]], name="Zona de amenaza (Cotopaxi)",
                   style_function=lambda f: {"color": "red", "fillColor": "red", "fillOpacity": 0.3, "weight": 1},
                   tooltip=folium.GeoJsonTooltip(fields=["taz", "nam"])).add_to(m)
    return m


def mapa_evacuacion(res, ruta="mapa_evacuacion.html"):
    o, d = res["origen"], res["destino"]
    m = _base([o["lat"], o["lon"]])
    c = res.get("comparacion")
    if c:
        folium.PolyLine(c["coords"], color="#dc2626", weight=4, dash_array="8", opacity=0.9,
                        tooltip=f"Grafo completo: {c['km']} km, " + ("CRUZA la zona" if c["cruza_zona"] else "no cruza")).add_to(m)
    if res.get("coords_salida"):
        folium.PolyLine(res["coords_salida"], color="#f59e0b", weight=6, tooltip="Salir de la zona de amenaza").add_to(m)
    folium.PolyLine(res["coords"], color="#16a34a", weight=5, tooltip=f"Ruta segura: {res['distancia_km']} km").add_to(m)
    if res.get("vehiculo"):
        folium.PolyLine(res["vehiculo"]["coords"], color="#2563eb", weight=4, tooltip="Vehículo de brigada").add_to(m)
    folium.Marker([o["lat"], o["lon"]], icon=_num("1", "#1d4ed8"), tooltip=o.get("nombre") or "Origen").add_to(m)
    folium.Marker([d["lat"], d["lon"]], icon=_num("2", "#15803d"),
                  tooltip=d["nombre"], popup=f"{d['nombre']}<br>cupo {d['cupo']}<br><a href='https://www.google.com/maps?q={d['lat']},{d['lon']}'>Google Maps</a>").add_to(m)
    folium.LayerControl().add_to(m)
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    m.save(str(ruta))
    return str(ruta)


COLORES = ["#2563eb", "#9333ea", "#ea580c", "#0d9488", "#be123c", "#4d7c0f"]


def mapa_brigada(res, ruta="mapa_brigada.html"):
    b = res["base"]
    m = _base([b["lat"], b["lon"]])
    folium.Marker([b["lat"], b["lon"]], tooltip=f"Base: {b['nombre']}", icon=folium.Icon(color="black", icon="home")).add_to(m)
    for v in res["viajes"]:
        col = COLORES[(v["numero"] - 1) % len(COLORES)]
        g = folium.FeatureGroup(name=f"Viaje {v['numero']}")
        folium.PolyLine(v["coords"], color=col, weight=4, opacity=0.8, tooltip=f"Viaje {v['numero']}: {v['km']} km, {v['minutos_total']} min").add_to(g)
        for p in v["paradas"]:
            folium.Marker([p["lat"], p["lon"]], icon=_num(p["orden"], col),
                          tooltip=f"Viaje {v['numero']} · {p['orden']}. {p['nombre']} ({p['condicion']})").add_to(g)
        dd = v["destino"]
        folium.Marker([dd["lat"], dd["lon"]], icon=folium.Icon(color="green", icon="ok"), tooltip=f"Viaje {v['numero']} → {dd['nombre']}").add_to(g)
        g.add_to(m)
    folium.LayerControl().add_to(m)
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    m.save(str(ruta))
    return str(ruta)
