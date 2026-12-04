# 🧭 Brújula Laboral CONALEP

**¿Qué carrera técnica, en qué plantel y en qué tipo de empresa te da más probabilidad de ganar bien en tu primer empleo?**

| | |
|---|---|
| **Categoría datos.gob.mx** | Educación |
| **Dataset** | *Egresados del Sistema CONALEP colocados en el sector productivo, 2025* (CONALEP, CSV) |
| **Stack** | pandas · scikit-learn · Streamlit · Groq API |
| **Integrantes** | Angel Manuel Zamarripa Nieblas (23020649) · Jesús Antonio Acevedo Urias (23020001) |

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

### Hallazgos para la exposición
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

## 🎤 Guion de la exposición (4 min)
**1. Categoría y dataset (≈40 s)**
"Nos tocó **Educación**. Usamos el dataset oficial de **egresados CONALEP colocados en 2025**: más de 10 mil jóvenes con su carrera, plantel, empresa y sueldo. El problema es que los jóvenes eligen carrera sin saber cuánto se gana con ella, y solo **18%** de los egresados gana más de $10,000 al mes, por encima del salario mínimo (~$9,582)." *(Gráfica 4)*

**2. Datos, variables y precisión (≈1 min)**
"Al limpiar descubrimos que **1,260 'colocados' en realidad siguen estudiando**: su 'empresa' era una universidad. Los separamos. También clasificamos el sector de cada empresa a partir de su nombre. El modelo usa 7 variables: estado, plantel, carrera, género, sector, si la empresa es formal y el mes de contratación. Con un **Random Forest** logramos **87.9% de accuracy**, 5.6 puntos arriba de adivinar siempre "no" (82.3%), y cuando el modelo dice 'buen sueldo', acierta 84% de las veces." *(Gráficas 5 y 7)*

**3. Hallazgos + Groq (≈50 s)**
"Mecatrónica es de las carreras que mejor pagan y Construcción la que menos. En la industria gana bien el 25%, contra 7% en negocios familiares. Y hay una **brecha de género de 7 puntos**. Groq toma todo esto y genera un **plan de carrera personalizado**: certificaciones, a qué empresas apuntar, un plan B y cómo negociar el primer sueldo." *(Gráficas 1, 2 y 3)*

**4. Demo en vivo (≈1.5 min)**
1. Nuevo León → **Don Víctor Gómez Garza** → Mecatrónica → Industria → 🟢 **~85%**.
2. Guanajuato → **San José** → Mecatrónica → Industria → 🟡 **~24%**. Cambiar a "Comercio y ventas" → 🔴 **~12%**. *"El mismo joven, con la misma carrera, cambia su futuro según el sector."*
3. Mostrar la gráfica **"¿Y si...?"** y las carreras del plantel.
4. **Generar mi plan de carrera** con Groq.

**Cierre:** "Con datos abiertos e IA, un joven puede elegir su carrera con información real y no a ciegas."

## ❓ Preguntas que les pueden hacer
- **¿Por qué el accuracy no es más alto?** El sueldo viene en rangos y dos egresados con el mismo perfil pueden ganar distinto. Como solo 18% gana más de $10,000, la línea base ya es 82%; por eso también reportamos el AUC (0.88).
- **¿Por qué pesa tanto el estado?** Refleja el mercado laboral local: en Nuevo León y San Luis Potosí hay mucha industria. También puede influir cómo reporta cada estado; por ejemplo, casi todos los registros de Jalisco aparecen en rangos bajos.
- **¿Para qué sirve el mes?** Hay temporadas de contratación: en julio, octubre y noviembre, 21–23% de los contratados gana más de $10,000, contra 10% en marzo. Sin el mes, el modelo da 87.6%.
- **¿Por qué quitaron a los que estudian?** Porque no tienen un empleo; su "sueldo" de $1,000–2,000 confundiría al modelo.
- **Limitaciones:** solo incluye a quienes consiguieron empleo, el sueldo está en rangos y el sector se infiere del nombre de la empresa.
- **¿Cómo lo mejorarían?** Agregando los datos de 2024 para ver tendencias y cruzando con la ENOE del INEGI para comparar contra jóvenes sin carrera técnica.
