"""
Genera el dataset sintético de viajes San Mateo -> Calle 85.

Por qué sintético: las fuentes abiertas (GTFS, validaciones, Encuesta de
Movilidad, IDEAM) no traen el tiempo real puerta a puerta de un viaje
con transbordos y su condición de retraso. Se construye una muestra que
parte de la base de conocimiento de la Actividad 2 (tiempo estimado por
reglas) y le suma factores que esas reglas no consideran: lluvia,
eventos en la vía, hora exacta, temporada de vacaciones y variabilidad
propia de cada ruta.

Uso:
    python src/generar_dataset.py               # 3000 viajes, semilla 42
    python src/generar_dataset.py --n 5000 --semilla 7
"""
import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from base_conocimiento import OPCIONES, coordenadas, opcion_recomendada, tiempo_por_opcion, tramos

RAIZ = Path(__file__).resolve().parent.parent
CARPETA_DATOS = RAIZ / "data"

DIAS = ["lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo"]

# Festivos de Colombia 2026 (Ley 51 de 1983 / calendario oficial)
FESTIVOS_2026 = {
    date(2026, 1, 1), date(2026, 1, 12), date(2026, 3, 23), date(2026, 4, 2),
    date(2026, 4, 3), date(2026, 5, 1), date(2026, 5, 18), date(2026, 6, 8),
    date(2026, 6, 15), date(2026, 6, 29), date(2026, 7, 13), date(2026, 7, 20),
    date(2026, 8, 7), date(2026, 8, 17), date(2026, 10, 12), date(2026, 11, 2),
    date(2026, 11, 16), date(2026, 12, 8), date(2026, 12, 25),
}

# Probabilidad de lluvia por mes en Bogotá (régimen bimodal: abr-may y oct-nov)
PROB_LLUVIA_MES = {1: .20, 2: .25, 3: .35, 4: .50, 5: .50, 6: .30,
                   7: .25, 8: .25, 9: .30, 10: .50, 11: .50, 12: .30}

# Meses o quincenas de vacaciones escolares: menos demanda
def es_vacaciones(fecha):
    return fecha.month == 1 or (fecha.month == 6 and fecha.day >= 15) or (fecha.month == 7 and fecha.day <= 15)

EVENTOS = ["ninguno", "manifestacion", "accidente", "obra"]
PROB_EVENTOS = [0.85, 0.04, 0.06, 0.05]

HORAS = np.arange(5, 22)           # 5:00 a 21:59
PESO_HORAS = np.array([6, 10, 10, 7, 4, 3, 3, 3, 3, 3, 4, 7, 9, 8, 5, 3, 2], dtype=float)
PESO_HORAS /= PESO_HORAS.sum()

UMBRAL_RETRASO_MIN = 10  # más de 10 minutos sobre lo estimado = retraso


def es_hora_pico(dia, festivo, hora):
    laboral = dia not in ("sabado", "domingo") and not festivo
    return laboral and (5 <= hora <= 8 or 16 <= hora <= 19)


def simular_viaje(rng, fecha):
    dia = DIAS[fecha.weekday()]
    festivo = fecha in FESTIVOS_2026
    dia_operativo = "domingo" if (dia == "domingo" or festivo) else dia
    hora = int(rng.choice(HORAS, p=PESO_HORAS))
    minuto = int(rng.integers(0, 60))
    pico = es_hora_pico(dia, festivo, hora)

    # Lluvia: más probable en la tarde
    p_lluvia = PROB_LLUVIA_MES[fecha.month] * (1.4 if hora >= 13 else 0.7)
    lluvia = round(float(rng.exponential(6.0)), 1) if rng.random() < p_lluvia else 0.0

    evento = str(rng.choice(EVENTOS, p=PROB_EVENTOS))

    # Opción elegida: el usuario sigue la recomendación del A* el 65 % de las veces
    validas = [o for o in OPCIONES if tiempo_por_opcion(o, dia_operativo, pico) is not None]
    recomendada = opcion_recomendada(dia_operativo, pico)
    opcion = recomendada if rng.random() < 0.65 else str(rng.choice(validas))
    estimado, transbordos = tiempo_por_opcion(opcion, dia_operativo, pico)

    # Factores que las reglas de la Actividad 2 no tienen en cuenta
    usa_b11 = "B11" in opcion
    demora = rng.normal(0, 6 if opcion == "L41_Ruta8" else 3)   # la zonal va en tráfico mixto
    demora += 0.6 * lluvia * (1.5 if pico else 1.0)
    if evento == "manifestacion":
        demora += rng.uniform(15, 35)          # bloqueo en Autosur: afecta todas las opciones
    elif evento == "accidente":
        demora += rng.uniform(5, 20)
    elif evento == "obra":
        demora += rng.uniform(8, 15) if usa_b11 else rng.uniform(0, 4)   # obra en la NQS
    if pico and hora in (6, 17):
        demora += rng.uniform(3, 8)            # punto más alto del pico
    if dia == "viernes" and pico and hora >= 16:
        demora += 5
    if es_vacaciones(fecha) and not festivo and dia not in ("sabado", "domingo"):
        demora -= rng.uniform(3, 8)
    if transbordos >= 2:
        demora += rng.uniform(0, 6)            # cada transbordo extra suma incertidumbre

    real = max(round(estimado * 0.85), round(estimado + demora))
    return {
        "fecha": fecha.isoformat(),
        "dia_semana": dia,
        "es_fin_de_semana": int(dia in ("sabado", "domingo")),
        "es_festivo": int(festivo),
        "mes": fecha.month,
        "hora_salida": f"{hora:02d}:{minuto:02d}",
        "hora": hora,
        "es_hora_pico": int(pico),
        "lluvia_mm": lluvia,
        "evento_via": evento,
        "opcion_ruta": opcion,
        "opcion_recomendada_astar": int(opcion == recomendada),
        "num_transbordos": transbordos,
        "tiempo_estimado_min": estimado,
        "tiempo_real_min": real,
        "diferencia_min": real - estimado,
        "retraso": int(real - estimado > UMBRAL_RETRASO_MIN),
    }


def generar(n=3000, semilla=42):
    rng = np.random.default_rng(semilla)
    inicio, fin = date(2026, 1, 1), date(2026, 11, 30)
    dias_totales = (fin - inicio).days + 1
    filas = []
    for i in range(n):
        fecha = inicio + timedelta(days=int(rng.integers(0, dias_totales)))
        fila = simular_viaje(rng, fecha)
        filas.append({"id_viaje": i + 1, **fila})
    df = pd.DataFrame(filas).sort_values(["fecha", "hora_salida"]).reset_index(drop=True)
    df["id_viaje"] = range(1, len(df) + 1)
    return df


def exportar_red():
    estaciones = pd.DataFrame(
        [{"estacion": k, "x": v[0], "y": v[1]} for k, v in coordenadas.items()])
    red = pd.DataFrame(tramos, columns=["origen", "destino", "ruta", "minutos_sin_trancon"])
    estaciones.to_csv(CARPETA_DATOS / "estaciones.csv", index=False)
    red.to_csv(CARPETA_DATOS / "tramos.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Genera el dataset sintético de viajes.")
    parser.add_argument("--n", type=int, default=3000, help="número de viajes")
    parser.add_argument("--semilla", type=int, default=42, help="semilla aleatoria")
    args = parser.parse_args()

    CARPETA_DATOS.mkdir(exist_ok=True)
    df = generar(args.n, args.semilla)
    ruta = CARPETA_DATOS / "viajes_transmilenio.csv"
    df.to_csv(ruta, index=False)
    exportar_red()
    print(f"Dataset guardado en {ruta.relative_to(RAIZ)}: {len(df)} viajes, {df.shape[1]} columnas")
    print(f"Viajes con retraso: {df['retraso'].sum()} ({df['retraso'].mean():.1%})")
