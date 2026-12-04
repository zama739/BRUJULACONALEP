"""
entrenar_modelo.py
Brújula Laboral CONALEP: predice si el primer empleo de un egresado CONALEP
pagará MÁS DE $10,000 al mes (por encima del salario mínimo general 2026, ≈ $9,582).

Datos: datos.gob.mx, "Egresados del Sistema CONALEP colocados en el sector productivo, 2025"

Ejecutar:  python entrenar_modelo.py
Genera:
  - modelo_brujula.pkl               (modelo + metadatos para la app)
  - data/egresados_limpio.csv        (datos limpios con sector, mes, etc.)
  - metricas.json                    (resultados para la exposición)
  - graficas/*.png                   (gráficas para las diapositivas)
"""
import json
import os
import warnings
from datetime import date

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from features import (COL_SUELDO, FEATURES_CAT, LINEA_SUELDO, ORDEN_RANGOS, limpiar_datos)

warnings.filterwarnings("ignore")
SEMILLA = 42
BASE = os.path.dirname(os.path.abspath(__file__))
RUTA_CSV = os.path.join(BASE, "data", "egresados_colocados_conalep_2025.csv")

# Variables del modelo: las de features.py + mes de contratación
X_CAT = FEATURES_CAT                          # entidad, plantel, carrera, genero, sector
X_NUM = ["empresa_formal", "mes"]
X_COLS = X_CAT + X_NUM


def crear_pipeline() -> Pipeline:
    prep = ColumnTransformer([
        ("categoricas", OneHotEncoder(handle_unknown="ignore", min_frequency=5), X_CAT),
        ("numericas", "passthrough", X_NUM),
    ])
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=SEMILLA,
                                n_jobs=-1)
    return Pipeline([("prep", prep), ("modelo", rf)])


def main():
    print("=" * 66)
    print(" BRÚJULA LABORAL CONALEP · egresados colocados 2025 (datos.gob.mx)")
    print("=" * 66)

    # ---------------- 1. Carga y limpieza ----------------
    crudo = pd.read_csv(RUTA_CSV, encoding="utf-8-sig")
    emp, todos, bitacora = limpiar_datos(crudo)
    print("\n[1] Limpieza de datos (pandas):")
    for b in bitacora:
        print("   -", b)

    X, y = emp[X_COLS], emp["buen_sueldo"]
    print(f"\n[2] y = buen_sueldo (gana más de ${LINEA_SUELDO:,} al mes)")
    print(f"    Con buen sueldo: {y.sum():,} de {len(y):,} ({y.mean():.1%})")
    print(f"    X ({len(X_COLS)} variables): {X_COLS}")

    # ---------------- 3. Validación cruzada ----------------
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEMILLA)
    scoring = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"]
    res = cross_validate(crear_pipeline(), X, y, cv=cv, scoring=scoring)
    m_cv = {m: float(np.mean(res[f"test_{m}"])) for m in scoring}
    d_cv = {m: float(np.std(res[f"test_{m}"])) for m in scoring}
    acc_base = float(np.mean(cross_validate(DummyClassifier(), X, y, cv=cv,
                                            scoring="accuracy")["test_score"]))
    # Mismo modelo SIN el mes (para mostrar honestamente cuánto aporta)
    X_sin_mes = [c for c in X_COLS if c != "mes"]
    pipe_sm = Pipeline([("prep", ColumnTransformer([
        ("c", OneHotEncoder(handle_unknown="ignore", min_frequency=5), X_CAT),
        ("n", "passthrough", ["empresa_formal"])])),
        ("modelo", RandomForestClassifier(300, min_samples_leaf=2, random_state=SEMILLA, n_jobs=-1))])
    acc_sin_mes = float(np.mean(cross_validate(
        pipe_sm, emp[X_sin_mes], y, cv=StratifiedKFold(5, shuffle=True, random_state=SEMILLA),
        scoring="accuracy")["test_score"]))

    print("\n[3] Validación cruzada estratificada (5 particiones x 3 repeticiones = 15 pruebas)")
    for m in scoring:
        print(f"    {m:18s}: {m_cv[m]:.3f} (± {d_cv[m]:.3f})")
    print(f"    Línea base (siempre 'no'): {acc_base:.3f} | Modelo sin 'mes': {acc_sin_mes:.3f}")

    # ---------------- 4. Predicción fuera de muestra ----------------
    oof = cross_val_predict(crear_pipeline(), X, y,
                            cv=StratifiedKFold(5, shuffle=True, random_state=SEMILLA),
                            method="predict_proba")[:, 1]
    pred = (oof >= 0.5).astype(int)
    cm = confusion_matrix(y, pred)
    acc_oof = accuracy_score(y, pred)
    print(f"\n[4] Fuera de muestra: accuracy = {acc_oof:.3f} | ROC-AUC = {roc_auc_score(y, oof):.3f}")
    print("    Matriz de confusión [[VN, FP], [FN, VP]]:", cm.tolist())
    print(classification_report(y, pred, target_names=["≤ $10,000", "> $10,000"]))

    # ---------------- 5. Modelo final + importancia ----------------
    modelo = crear_pipeline().fit(X, y)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y,
                                              random_state=SEMILLA)
    tmp = crear_pipeline().fit(X_tr, y_tr)
    imp = permutation_importance(tmp, X_te, y_te, n_repeats=10, random_state=SEMILLA,
                                 scoring="roc_auc", n_jobs=-1)
    importancias = (pd.Series(imp.importances_mean, index=X_COLS).clip(lower=0)
                    .sort_values(ascending=False))
    print("[5] Importancia de variables (caída en ROC-AUC al revolverla):")
    for k, v in importancias.items():
        print(f"    {k:16s} {v:.3f}")

    # ---------------- 6. Resúmenes para la app ----------------
    emp = emp.assign(prob_validacion=oof.round(4))
    todos.to_csv(os.path.join(BASE, "data", "egresados_limpio.csv"), index=False)

    paquete = {
        "modelo": modelo,
        "features": X_COLS,
        "linea_sueldo": LINEA_SUELDO,
        "tasa_nacional": float(y.mean()),
        "metricas_cv": m_cv, "desv_cv": d_cv,
        "accuracy_base": acc_base, "accuracy_sin_mes": acc_sin_mes,
        "accuracy_oof": float(acc_oof), "auc_oof": float(roc_auc_score(y, oof)),
        "matriz_confusion": cm.tolist(),
        "importancias": importancias.round(4).to_dict(),
        "bitacora_limpieza": bitacora,
        "n_registros": int(len(todos)), "n_empleados": int(len(emp)),
        "n_estudiando": int(todos["sigue_estudiando"].sum()),
        "sklearn_version": sklearn.__version__,
        "fecha_entrenamiento": str(date.today()),
        "fuente": "datos.gob.mx · Egresados del Sistema CONALEP colocados en el sector productivo, 2025",
    }
    joblib.dump(paquete, os.path.join(BASE, "modelo_brujula.pkl"), compress=3)
    resumen = {k: v for k, v in paquete.items() if k != "modelo"}
    with open(os.path.join(BASE, "metricas.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)

    generar_graficas(emp, cm, importancias, m_cv, acc_base)
    tam = os.path.getsize(os.path.join(BASE, "modelo_brujula.pkl")) / 1e6
    print(f"\n[6] Guardado: modelo_brujula.pkl ({tam:.1f} MB), metricas.json, "
          f"data/egresados_limpio.csv, graficas/")
    ok = "CUMPLE" if m_cv["accuracy"] >= 0.80 else "NO CUMPLE"
    print(f"\n>>> accuracy_score (validación cruzada) = {m_cv['accuracy']:.1%}  [{ok} >= 80%]")


def generar_graficas(emp, cm, importancias, m_cv, acc_base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    carpeta = os.path.join(BASE, "graficas")
    os.makedirs(carpeta, exist_ok=True)
    verde, rojo, azul, gris, tinta = "#059669", "#dc2626", "#2563eb", "#cbd5e1", "#1e293b"
    rosa = "#db2777"
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#94a3b8"})
    tasa_nac = emp["buen_sueldo"].mean()

    # 1. Carreras: % con buen sueldo (carreras con 80+ egresados)
    car = (emp.groupby("carrera")["buen_sueldo"].agg(["mean", "size"])
           .query("size >= 80").sort_values("mean"))
    fig, ax = plt.subplots(figsize=(9, 7.5))
    ax.barh(car.index, car["mean"] * 100,
            color=[verde if v >= tasa_nac else rojo for v in car["mean"]])
    ax.axvline(tasa_nac * 100, color=tinta, ls="--", lw=1)
    ax.text(tasa_nac * 100 + 0.5, -0.9, f"Promedio {tasa_nac:.0%}", fontsize=9)
    for i, (v, n) in enumerate(zip(car["mean"], car["size"])):
        ax.text(v * 100 + 0.5, i, f"{v:.0%}  (n={n:,})", va="center", fontsize=8)
    ax.set_xlabel("% de egresados que ganan más de $10,000 al mes")
    ax.set_title("¿Qué carrera CONALEP paga mejor? (2025)", loc="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(carpeta, "1_carreras_buen_sueldo.png"), dpi=160)
    plt.close(fig)

    # 2. Brecha de género por carrera (carreras con 40+ de cada género)
    g = emp.groupby(["carrera", "genero"])["buen_sueldo"].agg(["mean", "size"]).unstack()
    g = g[(g[("size", "F")] >= 40) & (g[("size", "M")] >= 40)]
    g = g.sort_values(("mean", "M"))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    yy = np.arange(len(g))
    ax.barh(yy + 0.2, g[("mean", "M")] * 100, height=0.4, color=azul, label="Hombres")
    ax.barh(yy - 0.2, g[("mean", "F")] * 100, height=0.4, color=rosa, label="Mujeres")
    ax.set_yticks(yy, g.index)
    ax.set_xlabel("% que gana más de $10,000")
    tot = emp.groupby("genero")["buen_sueldo"].mean()
    ax.set_title(f"Brecha de género: hombres {tot['M']:.0%} vs mujeres {tot['F']:.0%}",
                 loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(carpeta, "2_brecha_genero.png"), dpi=160)
    plt.close(fig)

    # 3. Sector de la empresa
    sec = emp.groupby("sector")["buen_sueldo"].agg(["mean", "size"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(sec.index, sec["mean"] * 100,
            color=[verde if v >= tasa_nac else rojo for v in sec["mean"]])
    for i, (v, n) in enumerate(zip(sec["mean"], sec["size"])):
        ax.text(v * 100 + 0.5, i, f"{v:.0%}  (n={n:,})", va="center", fontsize=8)
    ax.axvline(tasa_nac * 100, color=tinta, ls="--", lw=1)
    ax.set_xlabel("% que gana más de $10,000")
    ax.set_title("¿En qué tipo de empresa conviene trabajar?", loc="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(carpeta, "3_sector_empresa.png"), dpi=160)
    plt.close(fig)

    # 4. Distribución de sueldos
    dist = emp[COL_SUELDO].value_counts().reindex(ORDEN_RANGOS).fillna(0)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(range(len(dist)), dist.values,
           color=[rojo] * 5 + [verde] * 3)
    ax.set_xticks(range(len(dist)), [r.replace("$", "").replace(" - ", "–") for r in dist.index],
                  rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Egresados")
    ax.set_title(f"Sueldo del primer empleo: solo {tasa_nac:.0%} gana más de $10,000",
                 loc="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(carpeta, "4_distribucion_sueldos.png"), dpi=160)
    plt.close(fig)

    # 5. Matriz de confusión
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    ax.imshow(cm, cmap="Blues")
    et = ["≤ $10,000", "> $10,000"]
    ax.set_xticks([0, 1], et); ax.set_yticks([0, 1], et)
    ax.set_xlabel("Predicción del modelo"); ax.set_ylabel("Sueldo real")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i][j]:,}", ha="center", va="center", fontsize=17,
                    fontweight="bold", color="white" if cm[i][j] > cm.max() / 2 else tinta)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Matriz de confusión (fuera de muestra)", loc="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(carpeta, "5_matriz_confusion.png"), dpi=160)
    plt.close(fig)

    # 6. Importancia de variables
    nombres = {"plantel": "Plantel", "entidad": "Estado", "carrera": "Carrera",
               "mes": "Mes de contratación", "sector": "Sector de la empresa",
               "genero": "Género", "empresa_formal": "Empresa formal (S.A., S. de R.L.)"}
    imp = importancias.sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh([nombres.get(i, i) for i in imp.index], imp.values, color=azul)
    ax.set_xlabel("Importancia (caída en ROC-AUC al revolver la variable)")
    ax.set_title("¿Qué pesa más en el sueldo?", loc="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(carpeta, "6_importancia_variables.png"), dpi=160)
    plt.close(fig)

    # 7. Modelo vs línea base
    fig, ax = plt.subplots(figsize=(7, 4))
    et = ["Adivinar siempre\n'no gana > $10,000'", "Modelo\nRandom Forest"]
    vals = [acc_base, m_cv["accuracy"]]
    b = ax.bar(et, vals, color=[gris, azul], width=0.55)
    ax.axhline(0.80, color=rojo, ls="--", lw=1)
    ax.text(1.32, 0.805, "Meta 80%", color=rojo, fontsize=9)
    for bb, v in zip(b, vals):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.01, f"{v:.1%}", ha="center",
                fontweight="bold")
    ax.set_ylim(0.5, 0.9); ax.set_ylabel("accuracy_score")
    ax.set_title("Precisión en validación cruzada (15 pruebas)", loc="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(carpeta, "7_modelo_vs_linea_base.png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
