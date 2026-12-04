"""
features.py
Limpieza de datos e ingeniería de variables del proyecto
"Brújula Laboral CONALEP" (egresados colocados 2025, datos.gob.mx).

Lo usan entrenar_modelo.py y app.py, para que el modelo reciba
exactamente las mismas variables al entrenar y al predecir.
"""
import re
import unicodedata

import numpy as np
import pandas as pd

COL_SUELDO = "sueldo_mensual_expresado_mnx"

# Rangos de sueldo del CSV, en orden, con su punto medio (para promedios)
RANGOS_SUELDO = {
    "$1,000 - 2,000": 1500,
    "$2,001 - 4,000": 3000,
    "$4,001 - 6,000": 5000,
    "$6,001 - 8,000": 7000,
    "$8,001 - 10,000": 9000,
    "$10,001 - 15,000": 12500,
    "$15,001 - 20,000": 17500,
    "Más de 20,001": 22500,
}
ORDEN_RANGOS = list(RANGOS_SUELDO)
# "Buen sueldo" = más de $10,000 al mes. El sueldo viene en rangos, así que la línea debe caer en el
# borde de un rango; $10,000 es el borde más cercano por encima del salario mínimo general 2026
# ($315.04 diarios ≈ $9,582 al mes).
RANGOS_BUEN_SUELDO = ORDEN_RANGOS[5:]
LINEA_SUELDO = 10000

MESES = {"ene": 1, "feb": 2, "mar": 3, "abr": 4, "may": 5, "jun": 6, "jul": 7,
         "ago": 8, "sep": 9, "oct": 10, "nov": 11, "dic": 12}

# ---------------------------------------------------------------
# Clasificación del sector de la empresa (por palabras clave)
# El orden importa: gana la primera regla que coincide.
# ---------------------------------------------------------------
SECTORES = [
    ("Negocio propio o familiar",
     r"^(EMPRESA|EMPRESA PRIVADA|PRIVADO|PARTICULAR|CASA PARTICULAR|COMERCIO|COMERCIANTE|"
     r"SIN NOMBRE|SIN DATO|NA|N A|CAMPO|ALBANIL)$|NEGOCIO PROPIO|NEGOCIO FAMILIAR|"
     r"EMPRESA FAMILIAR|EMPRENDIMIENTO|AUTOEMPLE|TRABAJO INDEPENDIENTE|POR SU CUENTA|"
     r"HERRERIA|CARNICERIA|BARBERIA|ESTETICA|PELUQUERIA"),
    ("Salud",
     r"HOSPITAL|IMSS|IMMS|ISSSTE|ISSSTE|CLINICA|MEDIC|SALUD|FARMACI|CRUZ ROJA|SANATORIO|"
     r"DENTAL|ENFERMER|OPTICA|CONSULTORIO|CAISES|\bUMF\b|\bHGP\b|\bHGZ\b|\bHG\b|"
     r"JURI[S]?DICCION SANITARIA|CESSA|LABORATORIO|PEDIATR|GERIATR|ASILO|ESTANCIA"),
    ("Gobierno",
     r"GOBIERNO|MUNICIP|AYUNTAMIENTO|SECRETARIA|PRESIDENCIA|FISCALIA|\bCFE\b|PEMEX|"
     r"INSTITUTO NACIONAL|\bDIF\b|SEDENA|GUARDIA NACIONAL|POLICIA|TRIBUNAL|CONGRESO|"
     r"PROTECCION CIVIL|OBRAS PUBLICAS|UMAPS|AGUA POTABLE|SAPAS|JUMAPA|CONAGUA"),
    ("Educación",
     r"UNIVERSIDAD|ESCUELA|COLEGIO|INSTITUTO TECNO|TECNOLOGICO DE|FACULTAD|PRIMARIA|"
     r"SECUNDARIA|PREPARATORIA|CONALEP|KINDER|JARDIN DE NI|GUARDERIA|UNITEC|\bUV\b|ITESCO"),
    ("Alimentos y turismo",
     r"HOTEL|RESTAURA|CAFE|COCINA|POLLO|TACO|PIZZA|BURGER|STARBUCKS|BAR\b|BANQUETE|"
     r"PANADER|COMIDA|MARISCO|SUSHI|KFC|MC ?DONALD|DOMINO|CARL S|VIPS|SANBORNS|TORTILL|"
     r"POSADAS|RESORT|SUITES|\bINN\b|FIESTA AMERICANA|CITY EXPRESS|LITTLE CAESARS|"
     r"ASADOR|MISSION HILLS|TAQUERIA|CINTERMEX|ZOOLOGICO|PARQUE|XCARET|ALIMENTOS Y BEBIDAS"),
    ("Transporte y logística",
     r"TRANSPORT|LOGIST|CASTORES|UBER|DIDI|FLEET|AEROBUS|VOLARIS|AEROMEXICO|AEROPUERTO|"
     r"AMAZON|MERCADO LIBRE|PAQUETER|ESTAFETA|DHL|FEDEX|FLETE|MUDANZA|SMART WAY|"
     r"OPTI EXPRESS|\bTLE\b|ALMACEN|MONTACARGA|ADUANA"),
    ("Automotriz",
     r"AUTO|MOTOR|NISSAN|\bFORD\b|GENERAL MOTORS|VOLKSWAGEN|\bVW\b|HONDA|TOYOTA|\bKIA\b|"
     r"MAZDA|\bBMW\b|CHRYSLER|STELLANTIS|TALLER|REFACCION|LLANT|MECANIC|HYUNDAI|NAVISTAR|"
     r"KENWORTH|DAIMLER|BOSCH|CONTINENTAL|DENSO|MAGNA|\bLEAR\b|YAZAKI|APTIV|DELPHI|VALEO|"
     r"\bZF\b|FAURECIA|NEMAK|METALSA|SCHAEFFLER|SHAEFFLER|GKN|FRISA|FLEXITEC|CARPRESO"),
    ("Industria y manufactura",
     r"INDUSTRI|MANUFACT|PLANTA|ACER|SIDERURG|METAL|PLAST|QUIMIC|ELECTRIC|ELECTRON|ENERG|"
     r"CONSTRUC|INGENIER|MAQUIN|MAQUILA|FABRIC|PRODUC|TECHNOLOG|EMPAQUE|ENVASE|PAPEL|"
     r"CEMENT|VIDRIO|TEXTIL|MINER|SOLDAD|JOHN DEERE|CATERPILLAR|SAFRAN|CELESTICA|MABE|"
     r"CONDUMEX|SKYWORKS|ESSITY|SUMITOMO|QUIBISA|MACFORMET|SOLARDEC|\bLEGO|MRO\b|"
     r"TELECOMUNIC|\bAFL\b|WHIRLPOOL|SAMSUNG|LG |FOXCONN|FLEX|JABIL|SANMINA|HONEYWELL|"
     r"SIEMENS|SCHNEIDER|ABB|PROLEC|VITRO|TERNIUM|CEMEX|ALPEK|ALFA|PEPSICO|BIMBO|"
     r"COCA|HEINEKEN|MODELO|NESTLE|LALA|SIGMA|KRIA|AGRO|INVERNADERO|GRANJA|EMPACADORA"),
    ("Comercio y ventas",
     r"WALMART|WAL MART|SORIANA|CHEDRAUI|COPPEL|ELEKTRA|LIVERPOOL|BODEGA|TIENDA|ABARROT|"
     r"COMERCIAL|SUPER|FERRETER|PAPELER|BOUTIQUE|ZAPATER|DISTRIBUIDORA|AUTOZONE|HOME DEPOT|"
     r"SAMS|COSTCO|AURRERA|OFFICE|PLAZA|MERCADO|VENTA|OXXO|SEVEN ELEVEN|7 ELEVEN|"
     r"FARMACIAS GUADALAJARA|TELCEL|AT T|MOVISTAR|SUBURBIA|CINEPOLIS|CINEMEX"),
    ("Oficina, finanzas y servicios",
     r"BANCO|BANORTE|BBVA|SANTANDER|HSBC|BANAMEX|CITI|AZTECA|COMPARTAMOS|CAJA|FINANCI|"
     r"CONTADOR|CONTABLE|DESPACHO|NOTARIA|SEGUROS|ASESOR|CONSULTOR|CALL|TELEPERFORMANCE|"
     r"ATENTO|CORPORATIVO|SERVICIOS|SOFTWARE|SISTEMAS|COMPUTER|DATA|INFORMATICA|"
     r"PUBLISHING|GRAFIC|IMPRENTA|LIMPIEZA|SEGURIDAD PRIVADA|SERVICLIMAS"),
]
SECTOR_OTRO = "Otra empresa"
LISTA_SECTORES = [s for s, _ in SECTORES] + [SECTOR_OTRO]

_PATRON_EDU = (r"UNIVERSIDAD|^UV$|ITESCO|INSTITUTO TECNO|TECNOLOGICO DE|TECNOGICO|ESTUDIOS SUPERIORES|"
               r"FACULTAD|UNAM|ENTRAR A (LA )?(ESCUELA|UNIV|FACULTAD)|CUICALLI|COLEGIO|ESCUELA|"
               r"UNIVERSITARIO|ESTUDIAR")
_PATRON_FORMAL = r"S\.? ?A\.?( DE C|$| |,)|S\.? ?DE ?R\.? ?L|SAPI|S\.C\.|A\.C\.|S\. ?A\. ?B|\bINC\b|\bLLC\b"

# Variables de entrada (X) del modelo
FEATURES_CAT = ["entidad", "plantel", "carrera", "genero", "sector"]
FEATURES_NUM = ["empresa_formal"]
FEATURES = FEATURES_CAT + FEATURES_NUM


def _sin_acentos_mayus(texto) -> str:
    t = unicodedata.normalize("NFD", str(texto).upper())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


def _nombre_limpio(texto) -> str:
    """Normaliza un nombre de empresa para clasificarlo."""
    t = _sin_acentos_mayus(texto)
    t = re.sub(r"[^A-Z0-9 ]", " ", t)
    return " ".join(t.split())


def clasificar_sector(nombre_empresa) -> str:
    n = _nombre_limpio(nombre_empresa)
    for sector, patron in SECTORES:
        if re.search(patron, n):
            return sector
    return SECTOR_OTRO


def limpiar_datos(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Regresa (empleados, todos, bitacora).
    - todos: todos los registros limpios, con la columna 'sigue_estudiando'
    - empleados: solo quienes realmente trabajan (los que usa el modelo)
    """
    bit = []
    df = df.copy()
    n0 = len(df)
    for c in ["entidad", "plantel", "genero", "nombre_empresa", "carrera", COL_SUELDO, "periodo"]:
        df[c] = df[c].astype(str).str.strip()

    # 1) Nombres de estado unificados con el resto de datasets
    df["entidad"] = df["entidad"].replace({"Estado de México": "México"})

    # 2) Carreras inválidas (p. ej. '0')
    malas = ~df["carrera"].str.contains(r"[A-Za-zÁÉÍÓÚáéíóú]", regex=True)
    if malas.any():
        bit.append(f"Registros con carrera inválida eliminados: {int(malas.sum())}")
    df = df[~malas]

    # 3) Rango de sueldo válido
    invalido = ~df[COL_SUELDO].isin(ORDEN_RANGOS)
    if invalido.any():
        bit.append(f"Registros con rango de sueldo no reconocido eliminados: {int(invalido.sum())}")
    df = df[~invalido]

    # 4) Mes de colocación (el CSV mezcla formatos: 'Julio 2025 (mensual)', 'ago-25', 'Octubre')
    df["mes"] = df["periodo"].str.lower().str[:3].map(MESES)
    bit.append(f"Periodo homologado a mes (1-12): {df['periodo'].nunique()} formatos distintos -> 12 meses")

    # 5) Egresados que en realidad siguen estudiando (la 'empresa' es una universidad
    #    y el ingreso es de $1,000-2,000): no son empleos, se separan del modelo
    nombre = df["nombre_empresa"].map(_sin_acentos_mayus)
    es_edu = nombre.str.contains(_PATRON_EDU, regex=True)
    df["sigue_estudiando"] = (es_edu & (df[COL_SUELDO] == ORDEN_RANGOS[0])).astype(int)
    bit.append(f"Egresados que siguen estudiando (separados del modelo): "
               f"{int(df['sigue_estudiando'].sum())}")

    # 6) Variables derivadas
    df["sector"] = df["nombre_empresa"].map(clasificar_sector)
    df["empresa_formal"] = df["nombre_empresa"].str.upper().str.contains(
        _PATRON_FORMAL, regex=True).astype(int)
    df["sueldo_estimado"] = df[COL_SUELDO].map(RANGOS_SUELDO)
    df["buen_sueldo"] = df[COL_SUELDO].isin(RANGOS_BUEN_SUELDO).astype(int)
    df["rango_orden"] = df[COL_SUELDO].map({r: i for i, r in enumerate(ORDEN_RANGOS)})

    todos = df.reset_index(drop=True)
    empleados = todos[todos["sigue_estudiando"] == 0].reset_index(drop=True)
    bit.append(f"Registros: {n0} originales -> {len(todos)} válidos -> "
               f"{len(empleados)} con empleo (base del modelo)")
    return empleados, todos, bit


def fila_para_prediccion(entidad, plantel, carrera, genero, sector, empresa_formal) -> pd.DataFrame:
    return pd.DataFrame([{
        "entidad": entidad, "plantel": plantel, "carrera": carrera, "genero": genero,
        "sector": sector, "empresa_formal": int(empresa_formal),
    }])[FEATURES]
