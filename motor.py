# Motor de cálculo del tablero · Grupo 4 · MRR-churn-GBT-v1.0
# Reproduce exactamente las Fases VI y VII del cuaderno con el modelo congelado.
import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent


def buscar(nombre, carpetas=("datos", "modelo", ".")):
    """Encuentra un archivo en datos/, modelo/ o la raíz del repositorio (según cómo se haya subido a GitHub)."""
    for c in carpetas:
        ruta = AQUI / c / nombre
        if ruta.exists():
            return ruta
    hallados = list(AQUI.rglob(nombre))
    return hallados[0] if hallados else AQUI / carpetas[0] / nombre


RUTA_MODELO = buscar("MRR-churn-GBT-v1.0.joblib", ("modelo", ".", "datos"))
RUTA_DATOS = buscar("Training_data-1.csv")

# ---------- Parámetros congelados del entrenamiento (no se recalculan con datos nuevos) ----------
UMBRAL = 0.32
MARGEN = 0.60
COSTO_CONTACTO = 2.0
COSTO_FIJO_BASE, CARTERA_BASE = 25000.0, 186743
DESCUENTO_MENSUAL, HORIZONTE_LTV = 0.01, 36
CHURN_RESIDUAL_ANUAL = 0.017731246474901298
TOPE_ARPU = 531.6892
ESPERADAS = ["Age", "Gender", "Tenure", "Usage Frequency", "Support Calls", "Payment Delay",
             "Subscription Type", "Contract Length", "Total Spend", "Last Interaction"]
NUMERICAS = ["Age", "Tenure", "Usage Frequency", "Support Calls", "Payment Delay", "Total Spend", "Last Interaction"]
CATEGORIAS = {"Gender": ["Female", "Male"], "Subscription Type": ["Basic", "Standard", "Premium"],
              "Contract Length": ["Monthly", "Quarterly", "Annual"]}
MEDIA_TRAIN = {"Age": 37.683, "Tenure": 31.843, "Usage Frequency": 16.091, "Support Calls": 2.489,
               "Payment Delay": 11.338, "Total Spend": 696.917, "Last Interaction": 13.657}
DE_TRAIN = {"Age": 10.902, "Tenure": 17.157, "Usage Frequency": 8.509, "Support Calls": 2.478,
            "Payment Delay": 7.274, "Total Spend": 202.116, "Last Interaction": 8.459}
# Importancia por permutación del modelo congelado (Avance 2, hoja 18; caída media de AUC)
IMPORTANCIA = pd.DataFrame({
    "Variable": ["Llamadas a soporte", "Gasto total", "Edad", "Tipo de contrato", "Atraso de pago",
                 "Género", "Última interacción", "Antigüedad", "Frecuencia de uso", "Plan"],
    "Caida_AUC": [0.0826, 0.0422, 0.0216, 0.0188, 0.0173, 0.0047, 0.0042, 0.0013, 0.0008, 0.0002]})
IMPORTANCIA["Participacion"] = IMPORTANCIA["Caida_AUC"] / IMPORTANCIA["Caida_AUC"].sum()

MOTORES = ["Más de 5 llamadas a soporte", "Gasto total menor a USD 500", "Edad mayor de 50 años",
           "Contrato mensual", "Atraso de pago mayor a 20 días"]
TACTICA_CRITICO = {
    "Más de 5 llamadas a soporte": "Llamada del gerente de cuenta en 24 h + cierre del caso + mes de cortesía",
    "Gasto total menor a USD 500": "Paquete de valor: upgrade de plan sin costo por 3 meses",
    "Edad mayor de 50 años": "Acompañamiento asistido: línea preferente + sesión guiada de uso",
    "Contrato mensual": "Migración a contrato anual con 2 meses de descuento",
    "Atraso de pago mayor a 20 días": "Plan de pago sin recargo + débito automático",
    "Sin regla (patrón combinado)": "Encuesta de salida anticipada + oferta personalizada del gerente",
}
TACTICA_VULNERABLE = {
    "5 llamadas a soporte (una más activa el motor)": "Seguimiento proactivo de tickets + técnico asignado",
    "Atraso de 19 a 20 días": "Débito automático con 5 % de descuento",
    "Gasto de USD 500 a 525": "Bundle con permanencia de 12 meses",
    "Edad de 50 años": "Programa de acompañamiento antes de cumplir 51",
    "Contrato trimestral con desgaste": "Renovación anticipada a anual con precio congelado",
}
CANAL = {"Riesgo Crítico": "Llamada personal (24 h)", "Vulnerable": "Correo + WhatsApp (7 días)",
         "Leal": "Campaña digital (mensual)"}
NIVELES = ["Riesgo Crítico", "Vulnerable", "Leal"]


def _clave(t):
    t = unicodedata.normalize("NFKD", str(t)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", t.lower())


def leer_archivo(origen, nombre=""):
    """Lee CSV o Excel (ruta o archivo subido) y homologa los nombres de columna."""
    nombre = (nombre or str(origen)).lower()
    if nombre.endswith((".xlsx", ".xls")):
        df = pd.read_excel(origen)
    else:
        df = pd.read_csv(origen, sep=None, engine="python")
    mapa = {_clave(c): c for c in ESPERADAS + ["CustomerID", "Churn"]}
    return df.rename(columns={c: mapa[_clave(c)] for c in df.columns if _clave(c) in mapa})


def preparar(df):
    df = df.copy()
    faltan = [c for c in ESPERADAS if c not in df.columns]
    for c in faltan:
        df[c] = np.nan
    if "CustomerID" not in df.columns:
        df.insert(0, "CustomerID", [f"NUEVO-{i + 1:06d}" for i in range(len(df))])
    df["CustomerID"] = df["CustomerID"].astype(str)
    for c in NUMERICAS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c, validos in CATEGORIAS.items():
        s = df[c].astype("string").str.strip().str.capitalize()
        df[c] = s.where(s.isin(validos)).astype(object).where(lambda x: x.notna(), np.nan)
    if "Churn" in df.columns:
        df["Churn"] = pd.to_numeric(df["Churn"], errors="coerce")
    return df, faltan


def cargar_modelo():
    return joblib.load(RUTA_MODELO)


def puntuar(df, modelo):
    """Probabilidad, alerta, motores, dinero, niveles y prescripción por cliente."""
    df = df.copy()
    df["prob_fuga"] = modelo.predict_proba(df[ESPERADAS])[:, 1]
    df["alerta"] = (df["prob_fuga"] >= UMBRAL).astype(int)
    df["Veredicto"] = np.where(df["alerta"] == 1, "SE VA", "SE QUEDA")

    reglas = pd.DataFrame({
        MOTORES[0]: df["Support Calls"] > 5,
        MOTORES[1]: df["Total Spend"] < 500,
        MOTORES[2]: df["Age"] > 50,
        MOTORES[3]: df["Contract Length"] == "Monthly",
        MOTORES[4]: df["Payment Delay"] > 20,
    }).fillna(False).astype(bool)
    df["motores_activos"] = reglas.sum(axis=1)
    df["motor_principal"] = np.where(reglas.any(axis=1), reglas.idxmax(axis=1), "Sin regla (patrón combinado)")

    arpu = df["Total Spend"] / df["Tenure"].clip(lower=1)
    df["arpu"] = arpu.fillna(arpu.median()).clip(upper=TOPE_ARPU).round(2)
    q0 = 1 - (1 - CHURN_RESIDUAL_ANUAL) ** (1 / 12)
    t = np.arange(1, HORIZONTE_LTV + 1)
    factor = (((1 - q0) ** (t - 1)) / ((1 + DESCUENTO_MENSUAL) ** t)).sum()
    df["ltv_sano"] = (df["arpu"] * MARGEN * factor).round(2)
    df["riesgo_mes"] = (df["prob_fuga"] * df["arpu"]).round(2)
    df["ltv_riesgo"] = (df["prob_fuga"] * df["ltv_sano"]).round(2)

    frontera = pd.DataFrame({
        "5 llamadas a soporte (una más activa el motor)": df["Support Calls"] == 5,
        "Atraso de 19 a 20 días": df["Payment Delay"].between(19, 20),
        "Gasto de USD 500 a 525": df["Total Spend"].between(500, 525),
        "Edad de 50 años": df["Age"] == 50,
        "Contrato trimestral con desgaste": (df["Contract Length"] == "Quarterly") & (df["Support Calls"] >= 4) & (df["Payment Delay"] >= 15),
    }).fillna(False).astype(bool)
    df["senal_frontera"] = np.where(frontera.any(axis=1), frontera.idxmax(axis=1), "")
    df["Nivel"] = np.select([df["alerta"] == 1, frontera.any(axis=1)], ["Riesgo Crítico", "Vulnerable"], default="Leal")

    upgrade = df["Subscription Type"].isin(["Basic", "Standard"]) & (df["Usage Frequency"].fillna(0) >= 20)
    df["Táctica"] = np.select(
        [df["Nivel"] == "Riesgo Crítico", df["Nivel"] == "Vulnerable", upgrade],
        [df["motor_principal"].map(TACTICA_CRITICO), df["senal_frontera"].map(TACTICA_VULNERABLE),
         "Oferta de upgrade a Premium (demanda latente)"],
        default="Programa de puntos y referidos")
    df["Canal"] = df["Nivel"].map(CANAL)
    df["Motivo"] = np.where(df["Nivel"] == "Riesgo Crítico", df["motor_principal"],
                            np.where(df["Nivel"] == "Vulnerable", df["senal_frontera"], "Sin señales de riesgo"))
    valor = np.where(df["Nivel"] == "Leal", df["ltv_sano"], np.maximum(df["ltv_riesgo"], df["ltv_sano"] * 0.10))
    df["Prioridad"] = pd.Series(valor, index=df.index).groupby(df["Nivel"]).rank(ascending=False, method="first").astype(int)
    return df, reglas


def evaluar(df, exito=0.30, incentivo=15.0, mascara=None):
    """ROI de contactar a un grupo: beneficio 12 m vs. costo (incentivo + contacto + fijo prorrateado)."""
    sub = df if mascara is None else df[mascara]
    fijo = COSTO_FIJO_BASE * len(df) / CARTERA_BASE
    beneficio = float((sub["prob_fuga"] * exito * sub["arpu"] * MARGEN * 12).sum())
    costo = len(sub) * (incentivo + COSTO_CONTACTO) + fijo
    return {"clientes": len(sub), "beneficio": beneficio, "costo": costo, "neto": beneficio - costo,
            "roi": (beneficio - costo) / costo if costo else float("nan")}


def equilibrio(df, incentivo=15.0):
    al = df[df["alerta"] == 1]
    fijo = COSTO_FIJO_BASE * len(df) / CARTERA_BASE
    ben_unit = float((al["prob_fuga"] * al["arpu"] * MARGEN * 12).sum())
    costo = len(al) * (incentivo + COSTO_CONTACTO) + fijo
    return costo / ben_unit if ben_unit else float("nan")


def estabilidad(df):
    e = pd.DataFrame({"Variable": NUMERICAS,
                      "Media entrenamiento": [MEDIA_TRAIN[c] for c in NUMERICAS],
                      "Media del archivo": [round(float(df[c].mean()), 3) for c in NUMERICAS]})
    e["Desvío (en DE)"] = ((e["Media del archivo"] - e["Media entrenamiento"]) / [DE_TRAIN[c] for c in NUMERICAS]).round(3)
    e["Lectura"] = np.where(e["Desvío (en DE)"].abs() < 0.10, "Estable", "Revisar")
    return e
