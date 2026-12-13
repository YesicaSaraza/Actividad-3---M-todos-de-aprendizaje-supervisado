"""
Sistema híbrido: reglas + A* (Actividad 2) y árboles entrenados (Actividad 3).

Para unas condiciones de viaje, calcula por cada opción de ruta:
  - el tiempo que estiman las reglas de la Actividad 2,
  - la probabilidad de retraso que da el árbol de clasificación,
  - el tiempo que predice el árbol de regresión,
y recomienda la opción con menor tiempo predicho.

Ejemplos:
    python src/predecir.py --dia martes --hora 7
    python src/predecir.py --dia viernes --hora 17 --lluvia 12 --evento manifestacion
    python src/predecir.py --dia domingo --hora 10
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from base_conocimiento import OPCIONES, opcion_recomendada, tiempo_por_opcion
from entrenar_modelo import CATEGORIAS, preparar_variables
from generar_dataset import DIAS, es_hora_pico

RAIZ = Path(__file__).resolve().parent.parent
MODELOS = RAIZ / "modelos"


def cargar_modelos():
    clasif = joblib.load(MODELOS / "arbol_clasificacion.joblib")
    regres = joblib.load(MODELOS / "arbol_regresion.joblib")
    columnas = json.loads((MODELOS / "columnas.json").read_text(encoding="utf-8"))
    return clasif, regres, columnas


def evaluar_opciones(dia, hora, lluvia=0.0, evento="ninguno", festivo=False, mes=6, modelos=None):
    """Devuelve un DataFrame con una fila por opción de ruta que opera ese día."""
    if dia not in DIAS:
        raise ValueError(f"Día no válido: {dia}")
    if not 0 <= hora <= 23:
        raise ValueError("La hora debe estar entre 0 y 23")
    if evento not in CATEGORIAS["evento_via"]:
        raise ValueError(f"Evento no válido: {evento}")
    clasif, regres, columnas = modelos or cargar_modelos()

    pico = es_hora_pico(dia, festivo, hora)
    dia_operativo = "domingo" if (dia == "domingo" or festivo) else dia
    filas = []
    for opcion in OPCIONES:
        resultado = tiempo_por_opcion(opcion, dia_operativo, pico)
        if resultado is None:
            continue  # la opción no opera (regla 1 de la Actividad 2)
        estimado, transbordos = resultado
        filas.append({
            "dia_semana": dia, "es_fin_de_semana": int(dia in ("sabado", "domingo")),
            "es_festivo": int(festivo), "mes": mes, "hora": hora, "es_hora_pico": int(pico),
            "lluvia_mm": lluvia, "evento_via": evento, "opcion_ruta": opcion,
            "num_transbordos": transbordos, "tiempo_estimado_min": estimado,
        })
    df = pd.DataFrame(filas)
    X = preparar_variables(df)[columnas]
    df["prob_retraso"] = clasif.predict_proba(X)[:, 1].round(3)
    df["tiempo_predicho_min"] = regres.predict(X).round(1)
    df["recomendada_reglas"] = df["opcion_ruta"] == opcion_recomendada(dia_operativo, pico)
    return df.sort_values("tiempo_predicho_min").reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description="Predice retraso y tiempo por opción de ruta.")
    p.add_argument("--dia", required=True, choices=DIAS)
    p.add_argument("--hora", required=True, type=int, help="hora de salida (0-23)")
    p.add_argument("--lluvia", type=float, default=0.0, help="lluvia en mm (0 = seco)")
    p.add_argument("--evento", default="ninguno", choices=CATEGORIAS["evento_via"])
    p.add_argument("--festivo", action="store_true", help="el día es festivo")
    p.add_argument("--mes", type=int, default=6, choices=range(1, 13))
    a = p.parse_args()

    df = evaluar_opciones(a.dia, a.hora, a.lluvia, a.evento, a.festivo, a.mes)
    print(f"\nViaje San Mateo -> Calle 85 | {a.dia} {a.hora:02d}:00 | "
          f"hora pico: {'sí' if df['es_hora_pico'].iloc[0] else 'no'} | "
          f"lluvia: {a.lluvia} mm | evento: {a.evento}\n")
    print(f"{'Opción':<14}{'Reglas (min)':>13}{'Árbol (min)':>13}{'P(retraso)':>12}")
    for _, f in df.iterrows():
        marca = "  <- A* Act. 2" if f["recomendada_reglas"] else ""
        print(f"{f['opcion_ruta']:<14}{f['tiempo_estimado_min']:>13}"
              f"{f['tiempo_predicho_min']:>13}{f['prob_retraso']:>12.0%}{marca}")
    mejor = df.iloc[0]
    print(f"\nRecomendación del sistema híbrido: {mejor['opcion_ruta']} "
          f"(~{mejor['tiempo_predicho_min']:.0f} min, "
          f"probabilidad de retraso {mejor['prob_retraso']:.0%})")


if __name__ == "__main__":
    main()
