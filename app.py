"""
app.py — Brújula Laboral CONALEP
¿Qué carrera técnica, en qué plantel y en qué tipo de empresa te da más
probabilidad de ganar MÁS DE $10,000 al mes en tu primer empleo?

Datos: datos.gob.mx (Egresados del Sistema CONALEP colocados en el sector productivo, 2025)
Modelo: scikit-learn (Random Forest) · IA: Groq API
Ejecutar:  streamlit run app.py
"""
import os

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from features import COL_SUELDO, LISTA_SECTORES, ORDEN_RANGOS

BASE = os.path.dirname(os.path.abspath(__file__))
RUTA_MODELO = os.path.join(BASE, "modelo_brujula.pkl")
RUTA_DATOS = os.path.join(BASE, "data", "egresados_limpio.csv")
MESES_NOMBRE = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio", "Agosto",
                "Septiembre", "Octubre", "Noviembre", "Diciembre"]

st.set_page_config(page_title="Brújula Laboral CONALEP", page_icon="🧭", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.5rem;}
div[data-testid="stMetric"] {background: rgba(5,150,105,0.06); border: 1px solid rgba(5,150,105,0.2);
    border-radius: 12px; padding: 12px 14px;}
.tarjeta {border-radius: 14px; padding: 18px 22px; color: white; margin: 6px 0 10px 0;}
.tarjeta h2 {margin: 0; color: white; font-size: 1.55rem;}
.tarjeta p {margin: 4px 0 0 0; font-size: 1rem; opacity: .95;}
.alta {background: linear-gradient(135deg,#047857,#10b981);}
.media {background: linear-gradient(135deg,#b45309,#f59e0b);}
.baja {background: linear-gradient(135deg,#b91c1c,#ef4444);}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------
# Carga
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="Cargando modelo...")
def cargar_paquete():
    try:
        return joblib.load(RUTA_MODELO)
    except Exception:
        # Si el .pkl no abre (otra versión de scikit-learn), se reentrena con el CSV
        import entrenar_modelo
        entrenar_modelo.main()
        return joblib.load(RUTA_MODELO)


@st.cache_data
def cargar_datos():
    todos = pd.read_csv(RUTA_DATOS)
    return todos, todos[todos["sigue_estudiando"] == 0].copy()


paq = cargar_paquete()
modelo = paq["modelo"]
FEATURES = paq["features"]
todos, emp = cargar_datos()
TASA_NAC = paq["tasa_nacional"]
LINEA = paq["linea_sueldo"]


def predecir(filas: pd.DataFrame):
    return modelo.predict_proba(filas[FEATURES])[:, 1]


def nivel(prob):
    if prob >= 0.35:
        return "alta", "🟢 Probabilidad ALTA de buen sueldo"
    if prob >= 0.20:
        return "media", "🟡 Probabilidad MEDIA de buen sueldo"
    return "baja", "🔴 Probabilidad BAJA de buen sueldo"


def pct(x):
    return f"{x:.0%}"


# ------------------------------------------------------------------
# Groq: detección dinámica de modelo + plan de carrera
# ------------------------------------------------------------------
MODELOS_PREFERIDOS = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b",
                      "meta-llama/llama-4-maverick-17b-128e-instruct",
                      "meta-llama/llama-4-scout-17b-16e-instruct", "openai/gpt-oss-20b",
                      "llama-3.1-8b-instant"]
EXCLUIR = ("whisper", "guard", "tts", "playai", "orpheus", "prompt", "compound", "allam", "embed")


def obtener_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.environ.get("GROQ_API_KEY")


@st.cache_data(ttl=3600, show_spinner=False)
def detectar_modelos_groq(api_key: str) -> list[str]:
    from groq import Groq
    activos = [m.id for m in Groq(api_key=api_key).models.list().data
               if getattr(m, "active", True)]
    texto = [m for m in activos if not any(e in m.lower() for e in EXCLUIR)]
    orden = [m for m in MODELOS_PREFERIDOS if m in texto]
    return orden + sorted(m for m in texto if m not in orden)


def generar_plan(api_key, modelos, ctx):
    from groq import Groq
    cliente = Groq(api_key=api_key)
    sistema = ("Eres orientador vocacional y de empleabilidad especializado en el CONALEP y en el "
               "mercado laboral técnico de México. Hablas directo a un estudiante joven, en español "
               "de México, con tono motivador pero realista. Usa SOLO los datos que se te dan; no "
               "inventes cifras. Solo menciona programas o becas si estás seguro de que existen.")
    usuario = f"""Datos del estudiante y resultado del modelo de Machine Learning (datos reales de egresados CONALEP 2025):

- Estado: {ctx['entidad']} · Plantel: {ctx['plantel']} · Carrera: {ctx['carrera']} · Género: {ctx['genero']}
- Sector donde quiere trabajar: {ctx['sector']} · Empresa formal: {ctx['formal']}
- Probabilidad estimada de ganar más de ${LINEA:,} al mes en su primer empleo: {ctx['prob']:.0%} (promedio nacional {TASA_NAC:.0%})
- Egresados reales de esa carrera en su plantel con más de ${LINEA:,}: {ctx['real_txt']}
- Sector con mayor probabilidad para su perfil: {ctx['mejor_sector']} ({ctx['prob_mejor_sector']:.0%})
- Carreras de su plantel con mayor probabilidad: {ctx['top_carreras']}
- Empresas donde se colocaron egresados de su carrera en su estado: {ctx['empresas']}
- Brecha de género en su carrera (hombres vs mujeres con buen sueldo): {ctx['brecha']}

Escribe un PLAN DE CARRERA en Markdown:
### 🎯 Tu panorama
(2–3 líneas interpretando su probabilidad frente al promedio)
### 🚀 5 acciones para aumentar tu sueldo
(numeradas y concretas: certificaciones o habilidades técnicas de su carrera, prácticas/servicio social estratégico, a qué sector y empresas apuntar —usa las de la lista—, cómo preparar CV/entrevista, y cómo negociar su primer sueldo)
### 🔄 Plan B
(si la probabilidad es baja: qué sector o carrera de su plantel le conviene, con base en los datos)
### 🤝 Impacto social
(1–2 líneas; si es mujer y hay brecha, incluye un consejo para cerrarla)
Máximo 350 palabras."""
    error = None
    for m in modelos[:4]:
        try:
            r = cliente.chat.completions.create(
                model=m, temperature=0.5, max_tokens=1200,
                messages=[{"role": "system", "content": sistema},
                          {"role": "user", "content": usuario}])
            return r.choices[0].message.content, m
        except Exception as e:
            error = e
    raise RuntimeError(f"Ningún modelo de Groq respondió: {error}")


api_key = obtener_api_key()
modelos_groq, error_groq = [], None
if api_key:
    try:
        modelos_groq = detectar_modelos_groq(api_key)
    except Exception as e:
        error_groq = str(e)

# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🧭 Brújula Laboral CONALEP")
    st.caption("Orientación vocacional basada en datos reales de egresados")
    st.divider()
    st.markdown("**🤖 Groq API**")
    if modelos_groq:
        st.success(f"Conectado · modelo activo:\n\n`{modelos_groq[0]}`")
    elif error_groq:
        st.error("No se pudo conectar con Groq. Revisa la API key.")
    else:
        st.warning("Falta `GROQ_API_KEY` en *secrets*.")
    st.divider()
    st.markdown(f"**¿Qué es 'buen sueldo'?**\n\nGanar **más de ${LINEA:,} al mes** en el primer "
                f"empleo, por encima del salario mínimo general 2026 (≈ $9,582 al mes).")
    st.markdown("🟢 ≥ 35% · 🟡 20–35% · 🔴 < 20%")
    st.divider()
    st.caption(f"📂 {paq['fuente']}  \n🧠 Modelo: {paq['fecha_entrenamiento']}")

# ------------------------------------------------------------------
# Encabezado
# ------------------------------------------------------------------
st.title("🧭 Brújula Laboral CONALEP")
st.markdown(
    f"**¿Qué carrera técnica, en qué plantel y en qué tipo de empresa te da más probabilidad "
    f"de ganar bien?** Esta app aprende de **{paq['n_empleados']:,} egresados reales** del "
    f"CONALEP colocados en 2025 y te orienta antes de elegir carrera o buscar empleo.")

tab1, tab2, tab3, tab4 = st.tabs(["🧭 Mi pronóstico", "📊 Panorama nacional",
                                  "🧠 El modelo", "ℹ️ Acerca de"])

# ==================================================================
# TAB 1 · MI PRONÓSTICO
# ==================================================================
with tab1:
    st.markdown("#### 1. Tu perfil")
    c1, c2, c3 = st.columns(3)
    estados = sorted(emp["entidad"].unique())
    entidad = c1.selectbox("Estado", estados, index=estados.index("Nuevo León"))
    planteles = sorted(emp.loc[emp["entidad"] == entidad, "plantel"].unique())
    plantel = c2.selectbox("Plantel CONALEP", planteles)
    carreras_pl = (emp.loc[emp["plantel"] == plantel, "carrera"].value_counts().index.tolist())
    carrera = c3.selectbox("Carrera", sorted(carreras_pl),
                           help="Carreras con egresados colocados en este plantel en 2025")

    c4, c5, c6, c7 = st.columns(4)
    genero = c4.radio("Género", ["M", "F"], horizontal=True,
                      format_func=lambda g: "Hombre" if g == "M" else "Mujer")
    sector = c5.selectbox("¿Dónde te gustaría trabajar?", LISTA_SECTORES,
                          index=LISTA_SECTORES.index("Industria y manufactura"))
    formal = c6.toggle("Empresa formal (S.A. de C.V., S. de R.L.)", value=True)
    mes = c7.selectbox("Mes en que buscarás empleo", range(1, 13), index=6,
                       format_func=lambda m: MESES_NOMBRE[m - 1])

    def fila(**cambios):
        base = {"entidad": entidad, "plantel": plantel, "carrera": carrera, "genero": genero,
                "sector": sector, "empresa_formal": int(formal), "mes": mes}
        base.update(cambios)
        return base

    X_in = pd.DataFrame([fila()])
    prob = float(predecir(X_in)[0])
    clase, etiqueta = nivel(prob)

    st.markdown("#### 2. Tu pronóstico")
    st.markdown(f"<div class='tarjeta {clase}'><h2>{etiqueta}: {prob:.0%}</h2>"
                f"<p>{carrera} · {plantel}, {entidad} · trabajando en {sector.lower()}</p></div>",
                unsafe_allow_html=True)
    st.progress(min(prob, 1.0), text=f"predict_proba → {prob:.1%} de ganar más de ${LINEA:,}")

    hist_pc = emp[(emp["plantel"] == plantel) & (emp["carrera"] == carrera)]
    hist_ec = emp[(emp["entidad"] == entidad) & (emp["carrera"] == carrera)]
    est_pl = todos[todos["plantel"] == plantel]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tu probabilidad", pct(prob), delta=f"{(prob - TASA_NAC) * 100:+.0f} pts vs nacional")
    k2.metric("Egresados reales con buen sueldo",
              pct(hist_pc["buen_sueldo"].mean()) if len(hist_pc) else "s/d",
              help="Tu carrera en tu plantel, datos 2025")
    k2.caption(f"{len(hist_pc)} egresados de {carrera} en {plantel}")
    sueldo_comun = hist_ec[COL_SUELDO].mode().iloc[0] if len(hist_ec) else "s/d"
    k3.metric("Sueldo más común", sueldo_comun, help=f"{carrera} en {entidad}")
    k4.metric("Siguen estudiando (plantel)", pct(est_pl["sigue_estudiando"].mean()),
              help="Egresados de tu plantel que continuaron a la universidad")

    # ---------- ¿Y si...? ----------
    st.markdown("#### 3. ¿Y si cambias algo?")
    g1, g2 = st.columns(2)
    with g1:
        filas_s = pd.DataFrame([fila(sector=s) for s in LISTA_SECTORES])
        ps = pd.DataFrame({"Sector": LISTA_SECTORES, "Probabilidad": predecir(filas_s)})
        ps["Elegido"] = ps["Sector"] == sector
        st.markdown("**Tu probabilidad según el sector de la empresa**")
        st.altair_chart(alt.Chart(ps).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("Probabilidad:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Sector:N", sort="-x", title=None),
            color=alt.condition("datum.Elegido", alt.value("#059669"), alt.value("#a7f3d0")),
            tooltip=["Sector", alt.Tooltip("Probabilidad:Q", format=".0%")]
        ).properties(height=330))
    with g2:
        filas_c = pd.DataFrame([fila(carrera=c) for c in carreras_pl])
        pc = pd.DataFrame({"Carrera": carreras_pl, "Probabilidad": predecir(filas_c)})
        pc["Elegida"] = pc["Carrera"] == carrera
        st.markdown(f"**Carreras de {plantel} ordenadas por probabilidad**")
        st.altair_chart(alt.Chart(pc).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("Probabilidad:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Carrera:N", sort="-x", title=None),
            color=alt.condition("datum.Elegida", alt.value("#2563eb"), alt.value("#bfdbfe")),
            tooltip=["Carrera", alt.Tooltip("Probabilidad:Q", format=".0%")]
        ).properties(height=max(200, 26 * len(pc))))

    g3, g4 = st.columns(2)
    with g3:
        st.markdown(f"**Sueldos reales de {carrera} en {entidad}**")
        if len(hist_ec):
            dist = (hist_ec[COL_SUELDO].value_counts().reindex(ORDEN_RANGOS).fillna(0)
                    .rename_axis("Rango").reset_index(name="Egresados"))
            dist["Tipo"] = [f"Hasta ${LINEA:,}"] * 5 + [f"Más de ${LINEA:,}"] * 3
            st.altair_chart(alt.Chart(dist).mark_bar(cornerRadiusEnd=3).encode(
                x=alt.X("Rango:N", sort=ORDEN_RANGOS, title=None, axis=alt.Axis(labelAngle=-30)),
                y="Egresados:Q",
                color=alt.Color("Tipo:N", scale=alt.Scale(
                    domain=[f"Hasta ${LINEA:,}", f"Más de ${LINEA:,}"], range=["#f87171", "#10b981"]),
                    legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["Rango", "Egresados"]).properties(height=280))
        else:
            st.info("Sin registros de esta carrera en el estado.")
    with g4:
        st.markdown(f"**Dónde se colocaron egresados de {carrera} en {entidad}**")
        top_emp = (hist_ec.groupby("nombre_empresa")
                   .agg(Egresados=("buen_sueldo", "size"), Buen_sueldo=("buen_sueldo", "mean"),
                        Sector=("sector", "first"))
                   .sort_values("Egresados", ascending=False).head(8).reset_index()
                   .rename(columns={"nombre_empresa": "Empresa"}))
        top_emp["% buen sueldo"] = (top_emp.pop("Buen_sueldo") * 100).round(0)
        st.dataframe(top_emp, hide_index=True, column_config={
            "% buen sueldo": st.column_config.ProgressColumn(format="%.0f%%", min_value=0,
                                                             max_value=100)})

    # ---------- Groq ----------
    st.divider()
    st.markdown("#### 4. 🤖 Tu plan de carrera con IA (Groq)")
    mejor = ps.sort_values("Probabilidad", ascending=False).iloc[0]
    top3 = pc.sort_values("Probabilidad", ascending=False).head(3)
    gen_car = emp[emp["carrera"] == carrera].groupby("genero")["buen_sueldo"].mean()
    brecha = (f"hombres {gen_car.get('M', float('nan')):.0%} vs mujeres "
              f"{gen_car.get('F', float('nan')):.0%}") if len(gen_car) == 2 else "sin datos suficientes"
    clave = f"plan::{entidad}::{plantel}::{carrera}::{genero}::{sector}::{formal}::{mes}"
    if st.button("✨ Generar mi plan de carrera", type="primary", disabled=not modelos_groq):
        ctx = {"entidad": entidad, "plantel": plantel, "carrera": carrera,
               "genero": "Hombre" if genero == "M" else "Mujer", "sector": sector,
               "formal": "sí" if formal else "no", "prob": prob,
               "real_txt": (f"{hist_pc['buen_sueldo'].mean():.0%} de {len(hist_pc)} egresados"
                            if len(hist_pc) else "sin datos"),
               "mejor_sector": mejor["Sector"], "prob_mejor_sector": mejor["Probabilidad"],
               "top_carreras": ", ".join(f"{r.Carrera} ({r.Probabilidad:.0%})"
                                         for r in top3.itertuples()),
               "empresas": ", ".join(top_emp["Empresa"].head(6)) or "sin datos",
               "brecha": brecha}
        with st.spinner("Groq está preparando tu plan..."):
            try:
                st.session_state[clave] = generar_plan(api_key, modelos_groq, ctx)
            except Exception as e:
                st.error(f"Error al consultar Groq: {e}")
    if not modelos_groq:
        st.info("Configura `GROQ_API_KEY` en los *secrets* para activar el plan con IA.")
    if clave in st.session_state:
        texto, usado = st.session_state[clave]
        with st.container(border=True):
            st.markdown(texto)
            st.caption(f"Generado con Groq · modelo `{usado}`")
        st.download_button("⬇️ Descargar mi plan (.md)",
                           f"# Plan de carrera · {carrera} ({plantel}, {entidad})\n\n"
                           f"Probabilidad de ganar más de ${LINEA:,}: {prob:.0%}\n\n{texto}",
                           file_name="mi_plan_de_carrera.md")

# ==================================================================
# TAB 2 · PANORAMA NACIONAL
# ==================================================================
with tab2:
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Egresados colocados", f"{paq['n_registros']:,}")
    a2.metric(f"Ganan más de ${LINEA:,}", pct(TASA_NAC))
    g_tot = emp.groupby("genero")["buen_sueldo"].mean()
    a3.metric("Brecha de género", f"{(g_tot['M'] - g_tot['F']) * 100:.0f} pts",
              help=f"Hombres {g_tot['M']:.0%} vs mujeres {g_tot['F']:.0%}", delta_color="off",
              delta=f"H {g_tot['M']:.0%} · M {g_tot['F']:.0%}")
    a4.metric("Siguen estudiando", f"{paq['n_estudiando']:,}",
              delta=f"{paq['n_estudiando'] / paq['n_registros']:.0%} del total", delta_color="off")

    minimo = st.slider("Mostrar carreras con al menos N egresados", 20, 300, 80, step=10)
    car = (emp.groupby("carrera")
           .agg(Probabilidad=("buen_sueldo", "mean"), Egresados=("buen_sueldo", "size"))
           .query("Egresados >= @minimo").reset_index())
    car["Nivel"] = car["Probabilidad"].apply(
        lambda v: "Arriba del promedio" if v >= TASA_NAC else "Debajo del promedio")
    st.markdown(f"**¿Qué carrera paga mejor? — % de egresados que gana más de ${LINEA:,}**")
    st.altair_chart(alt.Chart(car).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Probabilidad:Q", axis=alt.Axis(format="%"), title=None),
        y=alt.Y("carrera:N", sort="-x", title=None),
        color=alt.Color("Nivel:N", scale=alt.Scale(
            domain=["Arriba del promedio", "Debajo del promedio"], range=["#059669", "#ef4444"]),
            legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["carrera", alt.Tooltip("Probabilidad:Q", format=".0%"), "Egresados"]
    ).properties(height=max(250, 22 * len(car))))

    b1, b2 = st.columns(2)
    with b1:
        st.markdown("**Por estado**")
        est = (emp.groupby("entidad").agg(Probabilidad=("buen_sueldo", "mean"),
                                          Egresados=("buen_sueldo", "size"))
               .query("Egresados >= 30").reset_index())
        st.altair_chart(alt.Chart(est).mark_bar(cornerRadiusEnd=4, color="#2563eb").encode(
            x=alt.X("Probabilidad:Q", axis=alt.Axis(format="%"), title=None),
            y=alt.Y("entidad:N", sort="-x", title=None),
            tooltip=["entidad", alt.Tooltip("Probabilidad:Q", format=".0%"), "Egresados"]
        ).properties(height=max(250, 18 * len(est))))
        st.caption("Estados con al menos 30 egresados registrados.")
    with b2:
        st.markdown("**Brecha de género por carrera**")
        gg = (emp.groupby(["carrera", "genero"])["buen_sueldo"].agg(["mean", "size"])
              .reset_index())
        validas = gg.groupby("carrera")["size"].min()
        gg = gg[gg["carrera"].isin(validas[validas >= 40].index)]
        gg["Género"] = gg["genero"].map({"M": "Hombres", "F": "Mujeres"})
        st.altair_chart(alt.Chart(gg).mark_bar().encode(
            x=alt.X("mean:Q", axis=alt.Axis(format="%"), title=None),
            y=alt.Y("carrera:N", title=None),
            yOffset="Género:N",
            color=alt.Color("Género:N", scale=alt.Scale(domain=["Hombres", "Mujeres"],
                                                        range=["#2563eb", "#db2777"]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["carrera", "Género", alt.Tooltip("mean:Q", format=".0%"), "size"]
        ).properties(height=max(250, 34 * gg["carrera"].nunique())))

    st.markdown("**Por sector de la empresa**")
    sec = (emp.groupby("sector").agg(Probabilidad=("buen_sueldo", "mean"),
                                     Egresados=("buen_sueldo", "size")).reset_index())
    st.altair_chart(alt.Chart(sec).mark_bar(cornerRadiusEnd=4, color="#059669").encode(
        x=alt.X("Probabilidad:Q", axis=alt.Axis(format="%"), title=None),
        y=alt.Y("sector:N", sort="-x", title=None),
        tooltip=["sector", alt.Tooltip("Probabilidad:Q", format=".0%"), "Egresados"]
    ).properties(height=300))

# ==================================================================
# TAB 3 · EL MODELO
# ==================================================================
with tab3:
    mcv = paq["metricas_cv"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("accuracy_score (validación cruzada)", f"{mcv['accuracy']:.1%}",
              delta=f"{(mcv['accuracy'] - paq['accuracy_base']) * 100:+.1f} pts vs línea base")
    m2.metric("Línea base (siempre 'no')", f"{paq['accuracy_base']:.1%}")
    m3.metric("ROC-AUC", f"{mcv['roc_auc']:.2f}")
    m4.metric("Precisión cuando dice 'buen sueldo'", f"{mcv['precision']:.0%}")
    st.markdown(
        f"- **Algoritmo:** Random Forest (300 árboles) dentro de un `Pipeline` con One-Hot Encoding.\n"
        f"- **Variable objetivo (y):** `buen_sueldo` = 1 si el egresado gana **más de ${LINEA:,}** "
        f"al mes ({TASA_NAC:.0%} de los casos).\n"
        f"- **Evaluación:** validación cruzada estratificada 5 × 3 (15 pruebas) sobre "
        f"{paq['n_empleados']:,} egresados con empleo.\n"
        f"- Sin la variable *mes*, el modelo obtiene {paq['accuracy_sin_mes']:.1%}.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Matriz de confusión (fuera de muestra)**")
        st.dataframe(pd.DataFrame(paq["matriz_confusion"],
                                  index=[f"Real: ≤ ${LINEA:,}", f"Real: > ${LINEA:,}"],
                                  columns=[f"Pred: ≤ ${LINEA:,}", f"Pred: > ${LINEA:,}"]))
        st.caption(f"Accuracy fuera de muestra: {paq['accuracy_oof']:.1%} · "
                   f"ROC-AUC: {paq['auc_oof']:.2f}")
    with c2:
        nombres = {"plantel": "Plantel", "entidad": "Estado", "carrera": "Carrera",
                   "mes": "Mes de contratación", "sector": "Sector de la empresa",
                   "genero": "Género", "empresa_formal": "Empresa formal"}
        imp = pd.DataFrame({"Variable": [nombres[k] for k in paq["importancias"]],
                            "Importancia": list(paq["importancias"].values())})
        st.markdown("**¿Qué pesa más? (importancia por permutación)**")
        st.altair_chart(alt.Chart(imp).mark_bar(color="#2563eb", cornerRadiusEnd=4).encode(
            x="Importancia:Q", y=alt.Y("Variable:N", sort="-x", title=None)
        ).properties(height=240))

    st.markdown("**Variables de entrada (X)**")
    st.table(pd.DataFrame({
        "Variable": ["entidad", "plantel", "carrera", "genero", "sector", "empresa_formal", "mes"],
        "Descripción": [
            "Estado del plantel", "Plantel CONALEP donde estudió", "Carrera técnica cursada",
            "Hombre / Mujer",
            "Sector de la empresa (clasificado con palabras clave a partir del nombre)",
            "1 si la razón social es formal (S.A. de C.V., S. de R.L., etc.)",
            "Mes en que fue contratado (1–12)"]}))
    with st.expander("🧹 Bitácora de limpieza de datos (pandas)"):
        for linea in paq["bitacora_limpieza"]:
            st.markdown(f"- {linea}")
    with st.expander("⚠️ Limitaciones"):
        st.markdown(
            "- El sueldo viene en **rangos**, no en pesos exactos.\n"
            "- Solo incluye egresados **colocados**; no hay datos de quienes no consiguieron empleo.\n"
            "- El sector se infiere del nombre de la empresa, así que puede haber errores.\n"
            "- El estado y el plantel pesan mucho: reflejan el mercado laboral local.\n"
            "- Es una herramienta de **orientación**, no una garantía de sueldo.")

# ==================================================================
# TAB 4 · ACERCA DE
# ==================================================================
with tab4:
    st.markdown(f"""
### ¿Qué problema resuelve?
Cada año, miles de jóvenes eligen una carrera técnica **sin saber cuánto se gana con ella** en su
estado. Con los datos de 2025, solo el **{TASA_NAC:.0%}** de los egresados CONALEP colocados gana
más de ${LINEA:,} al mes, pero hay carreras y sectores donde esa cifra pasa del 50%.

### ¿Cómo funciona?
1. **Datos oficiales:** egresados CONALEP colocados en 2025 (datos.gob.mx), con estado, plantel,
   género, empresa, carrera y sueldo.
2. **Limpieza con pandas:** se separa a quienes siguen estudiando, se homologan los meses y se
   clasifica el sector de cada empresa.
3. **Modelo:** un Random Forest estima la probabilidad de ganar más de ${LINEA:,}.
4. **"¿Y si...?":** compara sectores y carreras para encontrar la mejor opción.
5. **Groq:** convierte el resultado en un plan de carrera personalizado.

### Integrantes del equipo
| Nombre | Matrícula |
|---|---|
| Angel Manuel Zamarripa Nieblas | 23020649 |
| Jesús Antonio Acevedo Urias | 23020001 |

### ¿Quién lo usa?
- **Estudiantes de secundaria** que están eligiendo carrera técnica.
- **Alumnos CONALEP** a punto de egresar que buscan su primer empleo.
- **Orientadores y áreas de vinculación** del CONALEP, para dirigir convenios con empresas.
""")
