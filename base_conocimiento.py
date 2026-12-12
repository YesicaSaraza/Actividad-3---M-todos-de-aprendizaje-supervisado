import math
import heapq

# 1. BASE DE CONOCIMIENTO (HECHOS DEL SISTEMA) - igual a la Actividad 2
coordenadas = {
    "San_Mateo": (0, 0),
    "Terreros": (1, 1),
    "Leon_XIII": (2, 2),
    "La_Despensa": (3, 3),
    "Bosa": (4, 3),
    "Guatoque_Veraguas": (11, 8),
    "Ricaurte": (12, 9),
    "Paloquemao": (12, 10),
    "Calle_85": (14, 17),
}

# (Origen, Destino, Ruta, Minutos_sin_trancon)
tramos = [
    # Opción 1: K43 + B11 en Ricaurte
    ("San_Mateo", "Terreros", "K43", 6),
    ("Terreros", "Leon_XIII", "K43", 5),
    ("Leon_XIII", "La_Despensa", "K43", 5),
    ("La_Despensa", "Ricaurte", "K43", 23),
    ("Ricaurte", "Calle_85", "B11", 25),
    # Opción 2: E42 + B11 en Paloquemao
    ("La_Despensa", "Bosa", "E42", 5),
    ("Bosa", "Paloquemao", "E42", 23),
    ("Paloquemao", "Calle_85", "B11", 22),
    # Opción 3: L41 + Ruta 8 (sirve los domingos)
    ("San_Mateo", "Bosa", "L41", 16),
    ("Bosa", "Guatoque_Veraguas", "L41", 22),
    ("Guatoque_Veraguas", "Calle_85", "Ruta_8", 43),
]

# Las tres opciones de viaje como secuencias de tramos (índices en `tramos`)
OPCIONES = {
    "K43_B11": [0, 1, 2, 3, 4],
    "K43_E42_B11": [0, 1, 2, 5, 6, 7],
    "L41_Ruta8": [8, 9, 10],
}


# 2. REGLAS LÓGICAS - igual a la Actividad 2
def evaluar_viaje(ruta, ruta_anterior, minutos_base, dia, es_hora_pico):
    # Regla 1: El B11 no trabaja los domingos ni festivos
    if ruta == "B11" and dia == "domingo":
        return None
    # Regla 2: en hora pico el trancón en Soacha sube el tiempo 48 %
    tiempo = minutos_base
    if es_hora_pico and ruta in ["K43", "E42", "L41"]:
        tiempo = round(minutos_base * 1.48)
    elif es_hora_pico:
        tiempo = round(minutos_base * 1.15)
    # Regla 3: si cambiamos de bus, sumamos tiempo de espera (transbordo)
    hubo_transbordo = (ruta_anterior is not None) and (ruta_anterior != ruta)
    if hubo_transbordo:
        tiempo += 10 if es_hora_pico else 4
    return tiempo, hubo_transbordo


# 3. BÚSQUEDA HEURÍSTICA (A*) - igual a la Actividad 2
def distancia_estimada(estacion_a, estacion_b):
    x1, y1 = coordenadas[estacion_a]
    x2, y2 = coordenadas[estacion_b]
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


def buscar_mejor_ruta(inicio, destino, dia="martes", es_hora_pico=True):
    cola = [(0, 0, inicio, None, [])]
    while cola:
        puntaje, minutos, actual, ruta_actual, camino = heapq.heappop(cola)
        if actual == destino:
            return minutos, camino
        for orig, dest, ruta, min_base in tramos:
            if orig == actual:
                resultado = evaluar_viaje(ruta, ruta_actual, min_base, dia, es_hora_pico)
                if resultado is not None:
                    costo_tramo, transbordo = resultado
                    nuevo_tiempo = minutos + costo_tramo
                    prioridad = nuevo_tiempo + distancia_estimada(dest, destino)
                    nuevo_camino = camino + [(orig, dest, ruta, costo_tramo, transbordo)]
                    heapq.heappush(cola, (prioridad, nuevo_tiempo, dest, ruta, nuevo_camino))
    return None


# 4. NUEVO EN LA ACTIVIDAD 3
def tiempo_por_opcion(opcion, dia, es_hora_pico):
    """Tiempo estimado por las reglas para una opción completa.

    Devuelve (minutos, numero_de_transbordos) o None si la opción no
    opera ese día (por ejemplo, B11 un domingo).
    """
    total, transbordos, ruta_anterior = 0, 0, None
    for i in OPCIONES[opcion]:
        _, _, ruta, minutos_base = tramos[i]
        resultado = evaluar_viaje(ruta, ruta_anterior, minutos_base, dia, es_hora_pico)
        if resultado is None:
            return None
        costo, hubo = resultado
        total += costo
        transbordos += int(hubo)
        ruta_anterior = ruta
    return total, transbordos


def opcion_recomendada(dia, es_hora_pico):
    """Opción que elegiría el A* de la Actividad 2."""
    resultado = buscar_mejor_ruta("San_Mateo", "Calle_85", dia, es_hora_pico)
    rutas = tuple(dict.fromkeys(paso[2] for paso in resultado[1]))
    for nombre, indices in OPCIONES.items():
        if tuple(dict.fromkeys(tramos[i][2] for i in indices)) == rutas:
            return nombre
    raise ValueError(f"Ruta no reconocida: {rutas}")
