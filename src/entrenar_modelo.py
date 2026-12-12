import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             mean_absolute_error, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text, plot_tree

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "data" / "viajes_transmilenio.csv"
MODELOS = RAIZ / "modelos"
RESULTADOS = RAIZ / "resultados"
SEMILLA = 42

AZUL, NARANJA, TEXTO, TEXTO_2 = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXTO,
                     "xtick.color": TEXTO_2, "ytick.color": TEXTO_2, "axes.spines.top": False,
                     "axes.spines.right": False})
NOTA = "Datos sintéticos (generar_dataset.py, semilla 42)"

DIA_A_NUMERO = {"lunes": 0, "martes": 1, "miercoles": 2, "jueves": 3,
                "viernes": 4, "sabado": 5, "domingo": 6}
VARIABLES_NUMERICAS = ["dia_num", "es_fin_de_semana", "es_festivo", "mes", "hora",
                       "es_hora_pico", "lluvia_mm", "num_transbordos", "tiempo_estimado_min"]
VARIABLES_CATEGORICAS = ["evento_via", "opcion_ruta"]
CATEGORIAS = {
    "evento_via": ["ninguno", "manifestacion", "accidente", "obra"],
    "opcion_ruta": ["K43_B11", "K43_E42_B11", "L41_Ruta8"],
}


def preparar_variables(df):
    """Convierte el DataFrame crudo en la matriz X que usa el modelo.

    No usa tiempo_real_min, diferencia_min ni retraso: se conocen solo al
    final del viaje y meterlas sería fuga de información.
    """
    X = df.copy()
    X["dia_num"] = X["dia_semana"].map(DIA_A_NUMERO)
    for col, cats in CATEGORIAS.items():
        X[col] = pd.Categorical(X[col], categories=cats)
    X = pd.get_dummies(X[VARIABLES_NUMERICAS + VARIABLES_CATEGORICAS],
                       columns=VARIABLES_CATEGORICAS, dtype=int)
    return X


def metricas_clasificacion(modelo, X, y):
    pred = modelo.predict(X)
    prob = modelo.predict_proba(X)[:, 1]
    return {
        "exactitud": round(accuracy_score(y, pred), 4),
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "sensibilidad_recall": round(recall_score(y, pred), 4),
        "f1": round(f1_score(y, pred), 4),
        "roc_auc": round(roc_auc_score(y, prob), 4),
    }


def _condicion_legible(nombre, umbral, va_izquierda):
    """Traduce 'evento_via_obra <= 0.5' a 'evento_via ≠ obra', etc."""
    for col in VARIABLES_CATEGORICAS:
        if nombre.startswith(col + "_"):
            valor = nombre[len(col) + 1:]
            return f"{col} {'≠' if va_izquierda else '='} {valor}"
    binarias = {"es_fin_de_semana", "es_festivo", "es_hora_pico"}
    if nombre in binarias:
        return f"{nombre} = {'no' if va_izquierda else 'sí'}"
    return f"{nombre} {'<=' if va_izquierda else '>'} {umbral:.2f}"


def _simplificar(condiciones):
    """Quita condiciones redundantes de una misma variable.

    'lluvia > 6.65 Y lluvia > 13.65' queda 'lluvia > 13.65';
    'evento ≠ obra Y evento = accidente' queda 'evento = accidente'.
    """
    limites, iguales, distintos, orden = {}, {}, {}, []
    for c in condiciones:
        var, op, valor = c.split(" ", 2)
        if var not in orden:
            orden.append(var)
        if op in ("<=", ">"):
            lo, hi = limites.get(var, (None, None))
            v = float(valor)
            if op == ">":
                lo = v if lo is None else max(lo, v)
            else:
                hi = v if hi is None else min(hi, v)
            limites[var] = (lo, hi)
        elif op == "=":
            iguales[var] = valor
        else:
            distintos.setdefault(var, []).append(valor)
    salida = []
    for var in orden:
        if var in iguales:
            salida.append(f"{var} = {iguales[var]}")
        elif var in distintos:
            salida.append(f"{var} ∉ {{{', '.join(distintos[var])}}}"
                          if len(distintos[var]) > 1 else f"{var} ≠ {distintos[var][0]}")
        else:
            lo, hi = limites[var]
            if lo is not None and hi is not None:
                salida.append(f"{lo:.2f} < {var} <= {hi:.2f}")
            elif lo is not None:
                salida.append(f"{var} > {lo:.2f}")
            else:
                salida.append(f"{var} <= {hi:.2f}")
    return salida


def reglas_si_entonces(modelo, columnas):
    """Recorre el árbol y escribe una regla SI-ENTONCES por cada hoja."""
    t = modelo.tree_
    reglas = []

    def recorrer(nodo, condiciones):
        if t.children_left[nodo] == -1:
            valores = t.value[nodo][0]
            clase = int(np.argmax(valores))
            n = int(t.n_node_samples[nodo])
            # Confianza ponderada por clase (el árbol usa class_weight="balanced")
            confianza = valores[clase] / valores.sum()
            reglas.append((condiciones, "RETRASO" if clase == 1 else "A TIEMPO", confianza, n))
            return
        nombre, umbral = columnas[t.feature[nodo]], t.threshold[nodo]
        recorrer(t.children_left[nodo], condiciones + [_condicion_legible(nombre, umbral, True)])
        recorrer(t.children_right[nodo], condiciones + [_condicion_legible(nombre, umbral, False)])

    recorrer(0, [])
    reglas = [(_simplificar(c), clase, conf, n) for c, clase, conf, n in reglas]
    reglas.sort(key=lambda r: (r[1] != "RETRASO", -r[3]))
    lineas = []
    for i, (conds, clase, conf, n) in enumerate(reglas, 1):
        lineas.append(f"Regla {i:02d}: SI " + "\n          Y ".join(conds) +
                      f"\n          ENTONCES {clase}  (confianza {conf:.0%}, {n} viajes de entrenamiento)\n")
    return "\n".join(lineas)


def figura_matriz(modelo, X, y):
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ConfusionMatrixDisplay.from_estimator(
        modelo, X, y, display_labels=["A tiempo", "Retraso"], cmap="Blues",
        colorbar=False, ax=ax)
    ax.set_title("Matriz de confusión – árbol de decisión\n(conjunto de prueba)", fontsize=10)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Valor real")
    fig.text(0.01, 0.01, NOTA, fontsize=7, color=TEXTO_2)
    fig.tight_layout()
    fig.savefig(RESULTADOS / "matriz_confusion.png", dpi=200)
    plt.close(fig)


def figura_importancia(modelo, columnas):
    imp = pd.Series(modelo.feature_importances_, index=columnas)
    imp = imp[imp > 0].sort_values()
    fig, ax = plt.subplots(figsize=(6, 0.35 * len(imp) + 1.2))
    ax.barh(imp.index, imp.values, color=AZUL, height=0.6)
    for i, v in enumerate(imp.values):
        ax.text(v + 0.005, i, f"{v:.2f}", va="center", fontsize=8, color=TEXTO)
    ax.set_xlabel("Importancia (reducción de impureza)")
    ax.set_title("Variables que usa el árbol para predecir el retraso", fontsize=10)
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)
    fig.text(0.01, 0.01, NOTA, fontsize=7, color=TEXTO_2)
    fig.tight_layout()
    fig.savefig(RESULTADOS / "importancia_variables.png", dpi=200)
    plt.close(fig)
    return imp.sort_values(ascending=False).round(4).to_dict()


def figura_profundidad(X, y):
    """F1 en entrenamiento vs validación cruzada según la profundidad."""
    cv = StratifiedKFold(5, shuffle=True, random_state=SEMILLA)
    profundidades = range(1, 13)
    ent, val = [], []
    for d in profundidades:
        res = cross_validate(DecisionTreeClassifier(max_depth=d, class_weight="balanced",
                                                    random_state=SEMILLA),
                             X, y, cv=cv, scoring="f1", return_train_score=True)
        ent.append(res["train_score"].mean())
        val.append(res["test_score"].mean())
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(profundidades, ent, color=AZUL, lw=2, marker="o", ms=5)
    ax.plot(profundidades, val, color=NARANJA, lw=2, marker="o", ms=5)
    ax.text(12.2, ent[-1], "Entrenamiento", color=TEXTO, va="center", fontsize=8)
    ax.text(12.2, val[-1], "Validación\ncruzada", color=TEXTO, va="center", fontsize=8)
    ax.set_xlim(0.5, 14.5)
    ax.set_xlabel("Profundidad máxima del árbol")
    ax.set_ylabel("F1 (clase retraso)")
    ax.set_title("Sobreajuste: F1 según la profundidad del árbol", fontsize=10)
    ax.grid(color="#eeeeee")
    fig.text(0.01, 0.01, NOTA, fontsize=7, color=TEXTO_2)
    fig.tight_layout()
    fig.savefig(RESULTADOS / "curva_profundidad.png", dpi=200)
    plt.close(fig)
    return {int(d): {"f1_entrenamiento": round(e, 4), "f1_validacion": round(v, 4)}
            for d, e, v in zip(profundidades, ent, val)}


def figura_arbol(modelo, columnas):
    fig, ax = plt.subplots(figsize=(22, 10))
    plot_tree(modelo, feature_names=columnas, class_names=["A tiempo", "Retraso"],
              filled=True, rounded=True, impurity=False, proportion=True,
              fontsize=7, ax=ax, max_depth=4)
    ax.set_title("Árbol de decisión (primeros 4 niveles) – " + NOTA, fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTADOS / "arbol_decision.png", dpi=150)
    plt.close(fig)


def figura_regresion(y_real, pred_arbol, pred_reglas):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    lim = (min(y_real.min(), pred_reglas.min()) - 5, y_real.max() + 5)
    ax.plot(lim, lim, color="#999999", lw=1, ls="--")
    ax.scatter(y_real, pred_reglas, s=10, color=NARANJA, alpha=0.5,
               label="Reglas Actividad 2", edgecolors="none")
    ax.scatter(y_real, pred_arbol, s=10, color=AZUL, alpha=0.5,
               label="Árbol de regresión", edgecolors="none")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Tiempo real del viaje (min)")
    ax.set_ylabel("Tiempo predicho (min)")
    ax.set_title("Tiempo real vs. predicho (conjunto de prueba)", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(color="#eeeeee")
    fig.text(0.01, 0.01, NOTA, fontsize=7, color=TEXTO_2)
    fig.tight_layout()
    fig.savefig(RESULTADOS / "regresion_real_vs_predicho.png", dpi=200)
    plt.close(fig)


def main():
    MODELOS.mkdir(exist_ok=True)
    RESULTADOS.mkdir(exist_ok=True)
    df = pd.read_csv(DATOS)
    X = preparar_variables(df)
    y = df["retraso"]
    columnas = list(X.columns)

    X_ent, X_pru, y_ent, y_pru, idx_ent, idx_pru = train_test_split(
        X, y, df.index, test_size=0.2, stratify=y, random_state=SEMILLA)
    print(f"Entrenamiento: {len(X_ent)} viajes | Prueba: {len(X_pru)} viajes")
    print(f"Proporción de retrasos: {y.mean():.1%}")

    # ---------- 1. Árbol de decisión con búsqueda de hiperparámetros ----------
    cv = StratifiedKFold(5, shuffle=True, random_state=SEMILLA)
    rejilla = {"max_depth": [2, 3, 4, 5, 6, 8], "min_samples_leaf": [5, 10, 20, 40],
               "criterion": ["gini", "entropy"]}
    busqueda = GridSearchCV(
        DecisionTreeClassifier(class_weight="balanced", random_state=SEMILLA),
        rejilla, scoring="f1", cv=cv, n_jobs=-1)
    busqueda.fit(X_ent, y_ent)
    arbol = busqueda.best_estimator_
    print(f"Mejores hiperparámetros: {busqueda.best_params_} (F1 CV = {busqueda.best_score_:.3f})")

    # ---------- 2. Modelos de comparación ----------
    base = DummyClassifier(strategy="most_frequent").fit(X_ent, y_ent)
    bosque = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                    min_samples_leaf=5, random_state=SEMILLA, n_jobs=-1)
    bosque.fit(X_ent, y_ent)

    comparacion = {
        "Línea base (siempre 'a tiempo')": metricas_clasificacion(base, X_pru, y_pru),
        "Árbol de decisión": metricas_clasificacion(arbol, X_pru, y_pru),
        "Random Forest": metricas_clasificacion(bosque, X_pru, y_pru),
    }
    tabla = pd.DataFrame(comparacion).T
    print("\nComparación en el conjunto de prueba:")
    print(tabla.to_string())
    tabla.to_csv(RESULTADOS / "comparacion_modelos.csv", index_label="modelo")

    # ---------- 3. Reglas aprendidas ----------
    reglas = export_text(arbol, feature_names=columnas, class_names=["A_tiempo", "Retraso"],
                         show_weights=False)
    (RESULTADOS / "reglas_arbol.txt").write_text(reglas, encoding="utf-8")
    (RESULTADOS / "reglas_si_entonces.txt").write_text(
        reglas_si_entonces(arbol, columnas), encoding="utf-8")
    print(f"\nReglas del árbol guardadas en resultados/reglas_arbol.txt "
          f"({arbol.get_n_leaves()} hojas, profundidad {arbol.get_depth()})")

    # ---------- 4. Árbol de regresión: tiempo real vs reglas ----------
    y_tiempo = df["tiempo_real_min"]
    reg = GridSearchCV(DecisionTreeRegressor(random_state=SEMILLA),
                       {"max_depth": [3, 4, 5, 6, 8, 10], "min_samples_leaf": [5, 10, 20]},
                       scoring="neg_mean_absolute_error", cv=5, n_jobs=-1)
    reg.fit(X_ent, y_tiempo.loc[idx_ent])
    arbol_reg = reg.best_estimator_
    pred_reg = arbol_reg.predict(X_pru)
    real_pru = y_tiempo.loc[idx_pru].to_numpy()
    reglas_pru = df.loc[idx_pru, "tiempo_estimado_min"].to_numpy()
    mae_arbol = mean_absolute_error(real_pru, pred_reg)
    mae_reglas = mean_absolute_error(real_pru, reglas_pru)
    print(f"\nError absoluto medio del tiempo de viaje (prueba):")
    print(f"  Reglas de la Actividad 2: {mae_reglas:.2f} min")
    print(f"  Árbol de regresión:       {mae_arbol:.2f} min")

    # ---------- 5. Figuras y archivos ----------
    figura_matriz(arbol, X_pru, y_pru)
    importancia = figura_importancia(arbol, columnas)
    curva = figura_profundidad(X_ent, y_ent)
    figura_arbol(arbol, columnas)
    figura_regresion(real_pru, pred_reg, reglas_pru)

    joblib.dump(arbol, MODELOS / "arbol_clasificacion.joblib")
    joblib.dump(arbol_reg, MODELOS / "arbol_regresion.joblib")
    (MODELOS / "columnas.json").write_text(json.dumps(columnas, indent=2), encoding="utf-8")

    metricas = {
        "n_viajes": int(len(df)),
        "n_entrenamiento": int(len(X_ent)),
        "n_prueba": int(len(X_pru)),
        "proporcion_retraso": round(float(y.mean()), 4),
        "mejores_hiperparametros": busqueda.best_params_,
        "f1_validacion_cruzada": round(busqueda.best_score_, 4),
        "hojas_arbol": int(arbol.get_n_leaves()),
        "profundidad_arbol": int(arbol.get_depth()),
        "comparacion_prueba": comparacion,
        "importancia_variables": importancia,
        "curva_profundidad": curva,
        "regresion": {
            "mejores_hiperparametros": reg.best_params_,
            "mae_reglas_actividad2_min": round(mae_reglas, 2),
            "mae_arbol_regresion_min": round(mae_arbol, 2),
        },
    }
    (RESULTADOS / "metricas.json").write_text(
        json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nModelos en modelos/ y resultados en resultados/")


if __name__ == "__main__":
    main()
