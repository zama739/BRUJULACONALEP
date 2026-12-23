# 🧭 Brújula Laboral CONALEP

**¿Qué carrera técnica, en qué plantel y en qué tipo de empresa te da más probabilidad de ganar bien en tu primer empleo?**

**[Probar la app en línea](https://brujulaconalep-mjztlswoxpdwuigwnqzpdq.streamlit.app/)**

Si la página dice que la app está dormida, presiona "Yes, get this app back up!" y espera a que cargue.

| | |
|---|---|
| **Categoría datos.gob.mx** | Educación |
| **Dataset** | *Egresados del Sistema CONALEP colocados en el sector productivo, 2025* (CONALEP, CSV) |
| **Stack** | pandas · scikit-learn · Streamlit · Groq API |
| **Integrantes** | Angel Manuel Zamarripa Nieblas · Jesús Antonio Acevedo Urias |

## 🎯 Problema
Cada año, miles de jóvenes eligen carrera técnica **sin saber cuánto se gana con ella**. En 2025, solo el **18%** de los egresados CONALEP colocados ganó más de **$10,000 al mes**, una cifra por encima del salario mínimo general 2026 (~$9,582 al mes, $315.04 diarios). Pero hay estados y sectores donde esa cifra es mucho mayor.

**Usuarios:** estudiantes de secundaria que eligen carrera, alumnos CONALEP que buscan su primer empleo y orientadores o áreas de vinculación del CONALEP.

## 📊 Datos
- **10,733 registros**, cada uno un egresado con estado, plantel, género, empresa, carrera, rango de sueldo y mes.
- **Limpieza con pandas:**
  - Se separaron **1,260 egresados que en realidad siguen estudiando**: su "empresa" es una universidad y aparecen con $1,000–2,000. Si se dejaban, el modelo aprendería que estudiar es un empleo mal pagado.
  - Se homologó el periodo, que venía en 12 formatos distintos ("Julio 2025 (mensual)", "ago-25", "Octubre"), a un mes de 1 a 12.
  - Se clasificó el **sector de la empresa** a partir de su nombre (Industria, Automotriz, Salud, Comercio…).
  - Se detectaron empresas formales (S.A. de C.V., S. de R.L.) y se eliminó un registro con carrera inválida.
- **Base del modelo:** 9,472 egresados con empleo.

### Hallazgos
- 💡 **Mecatrónica** es de las carreras que mejor pagan (33% gana más de $10,000); **Construcción**, la que menos (3%).
- 🏭 En **industria y manufactura**, el 25% gana más de $10,000; en **negocio propio o familiar**, solo el 7%.
- ♀️ **Brecha de género:** 20% de los hombres gana más de $10,000, contra 14% de las mujeres.
- 🗺️ El estado pesa mucho: Nuevo León 33% vs Jalisco 5%.

## 🧠 Modelo
| | |
|---|---|
| **y** | `buen_sueldo` = 1 si gana **más de $10,000** al mes (17.7% de los casos) |
| **X (7)** | `entidad`, `plantel`, `carrera`, `genero`, `sector`, `empresa_formal`, `mes` |
| **Algoritmo** | Random Forest (300 árboles) en un `Pipeline` con One-Hot Encoding |
| **Evaluación** | Validación cruzada estratificada 5 × 3 (15 pruebas) |

| Métrica | Valor |
|---|---|
| **accuracy_score (validación cruzada)** | **87.9% ± 0.4%** ✅ |
| accuracy fuera de muestra | 88.0% |
| Línea base (decir siempre "no") | 82.3% |
| ROC-AUC | 0.88 |
| Precisión cuando dice "buen sueldo" | 84% |
| Sin la variable `mes` | 87.6% |

## 📱 La app
1. **🧭 Mi pronóstico:** eliges estado → plantel → carrera → género → sector → mes, y la app muestra tu probabilidad (`predict_proba`) con semáforo (🟢 ≥ 35% · 🟡 20–35% · 🔴 < 20%) y tarjetas `st.metric`.
   - **¿Y si...?:** cómo cambia tu probabilidad según el sector y qué carreras de tu plantel tienen mejor pronóstico.
   - Los sueldos reales de tu carrera en tu estado y las empresas donde se colocaron sus egresados.
   - **Plan de carrera con Groq:** 5 acciones, un plan B y el impacto social.
2. **📊 Panorama nacional:** carreras, estados, sectores y brecha de género.
3. **🧠 El modelo:** métricas, matriz de confusión, importancia de variables y limitaciones.

## 🚀 Cómo correrlo
**Local** (en una carpeta FUERA de OneDrive):
```bash
python -m venv .venv
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python entrenar_modelo.py         # opcional, tarda ~1 min: regenera el .pkl y las gráficas
```
Crea `.streamlit/secrets.toml` con tu clave (ver `secrets.toml.example`):
```toml
GROQ_API_KEY = "gsk_..."
```
```bash
streamlit run app.py
```
**GitHub → Streamlit Community Cloud:** sube todo excepto `secrets.toml` (ya está en `.gitignore`). Luego: New app → `app.py` → Advanced settings → Secrets → `GROQ_API_KEY = "gsk_..."` → Deploy.
Si el `.pkl` no abre por la versión de scikit-learn, la app reentrena sola (~1 min).

## 📌 Limitaciones y mejoras
- **Limitaciones:** solo incluye a quienes consiguieron empleo, el sueldo está en rangos y el sector se infiere del nombre de la empresa.
- **Siguiente paso:** agregar los datos de 2024 para ver tendencias y cruzarlos con la ENOE del INEGI para comparar contra jóvenes sin carrera técnica.
