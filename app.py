# =============================================================================
#  Tablero de mando · Ingeniería de Recurrencia y Blindaje de Ingresos MRR · Grupo 4
#  Ejecutar en la PC:   python -m streamlit run app.py
#  Publicar: Streamlit Community Cloud (ver README.md). No usa credenciales.
# =============================================================================
import hashlib
import io
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import motor as m

AZUL, CIAN, GRIS, ROJO = "#002D72", "#00FFFF", "#A7A9AC", "#C8102E"
FALTAN = [f for f in ["fases.json", "diag.json", "benchmark.json", "MRR-churn-GBT-v1.0.joblib"] if not m.buscar(f, ("datos", "modelo", ".")).exists()]
st.set_page_config(page_title="MRR Churn · Grupo 4", page_icon="📉", layout="wide")
st.markdown(f"""<style>
.block-container{{padding-top:1.4rem;max-width:1400px}}
h1,h2,h3{{color:{AZUL}}}
.banda{{background:{AZUL};color:#fff;border-radius:12px;padding:26px 28px;margin-bottom:14px}}
.banda h1{{color:#fff;font-size:34px;margin:0 0 6px;font-weight:800}}
.banda p{{color:#d8e4ff;margin:0;font-size:16px}}
.preg{{color:#5a6a85;font-size:14px;font-weight:600;margin:6px 0 0}}
.kpi{{background:{AZUL};color:#fff;border-radius:10px;padding:16px 18px;min-height:104px}}
.kpi .v{{color:{CIAN};font-size:30px;font-weight:800;line-height:1.2}}
.kpi .l{{font-size:17px;font-weight:700}}
.kpi.c{{background:{CIAN}}} .kpi.c .v,.kpi.c .l{{color:{AZUL}}}
.nota{{font-size:15px;color:#333}}
.ficha{{border:2px solid {AZUL};border-radius:10px;padding:14px 18px;font-size:17px}}
.tit{{color:{AZUL};font-size:20px;font-weight:800;margin:14px 0 4px}}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ utilidades visuales (estándar UNITEC)
def estilo(fig, alto=420):
    fig.update_layout(paper_bgcolor="white", plot_bgcolor="white", height=alto, showlegend=False,
                      font=dict(family="Arial", size=18, color=AZUL), margin=dict(l=10, r=40, t=10, b=10))
    fig.update_xaxes(showgrid=False, zeroline=False, tickfont=dict(size=18, color=AZUL), title_font=dict(size=20, color=AZUL))
    fig.update_yaxes(showgrid=False, zeroline=False, tickfont=dict(size=18, color=AZUL), title_font=dict(size=20, color=AZUL))
    return fig


def barras(etq, val, txt, col=None, alto=None, titulo=None):
    col = col or [AZUL] * len(val)
    fig = go.Figure(go.Bar(x=val, y=[f"<b>{e}</b>" for e in etq], orientation="h", marker_color=col,
                           marker_line_color=AZUL, marker_line_width=1, text=[f"<b>{t}</b>" for t in txt],
                           textposition="outside", textfont=dict(size=20, color=AZUL), cliponaxis=False))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(visible=False, range=[0, max(val) * 1.22 if len(val) else 1])
    if titulo:
        st.markdown(f"<div class='tit'>{titulo}</div>", unsafe_allow_html=True)
    st.plotly_chart(estilo(fig, alto or 70 + 56 * len(val)), width="stretch", config={"displayModeBar": False})


def kpis(items):
    cols = st.columns(len(items))
    for c, it in zip(cols, items):
        v, l, cian = (it + (False,))[:3]
        c.markdown(f"<div class='kpi{' c' if cian else ''}'><div class='v'>{v}</div><div class='l'>{l}</div></div>", unsafe_allow_html=True)
    st.write("")


def tabla(t, titulo=None):
    if titulo:
        st.markdown(f"<div class='tit'>{titulo}</div>", unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(t["r"], columns=t["c"]), hide_index=True, width="stretch")


def usd(x):
    return f"USD {x/1e6:,.2f} M" if abs(x) >= 1e5 else f"USD {x:,.0f}"


def num(s):
    try:
        return float(str(s).replace(",", "").replace("%", "").strip())
    except ValueError:
        return 0.0


# ------------------------------------------------------------------ datos y modelo
@st.cache_resource(show_spinner="Cargando el modelo congelado...")
def modelo():
    return m.cargar_modelo()


if FALTAN:
    st.error("Faltan estos archivos en el repositorio de GitHub: " + ", ".join(FALTAN)
             + ". Súbalos (dentro de la carpeta datos/ o modelo/, o en la raíz) y la app se actualiza sola.")
    st.stop()


@st.cache_data
def leer_json(nombre):
    return json.loads(m.buscar(nombre).read_text(encoding="utf-8"))


F, DG, B = leer_json("fases.json"), leer_json("diag.json"), leer_json("benchmark.json")
HUELLA_MODELO = hashlib.sha256(m.RUTA_MODELO.read_bytes()).hexdigest()

# ------------------------------------------------------------------ barra lateral
with st.sidebar:
    modo = st.radio("Modo", ["Proyecto (Fases I a VII)", "Diagnóstico", "Benchmark de modelos",
                             "Motor prescriptivo (simulador)", "Blind test (base nueva)"])
    st.link_button("Tablero publicado en Firebase", "https://laboratorio-cda68.web.app")
    st.caption(f"Modelo congelado MRR-churn-GBT-v1.0 · huella {HUELLA_MODELO[:12]}…")


def banda(sub):
    st.markdown(f"<div class='banda'><h1>Ingeniería de recurrencia y blindaje de ingresos MRR</h1>"
                f"<p>Grupo 4 · AN74202 · {sub} · modelo congelado MRR-churn-GBT-v1.0</p></div>", unsafe_allow_html=True)


def encabezado(pregunta, titulo, lead):
    st.markdown(f"<div class='preg'>{pregunta}</div>", unsafe_allow_html=True)
    st.markdown(f"## {titulo}")
    st.markdown(f"<div class='nota' style='font-size:16px;margin-bottom:12px'>{lead}</div>", unsafe_allow_html=True)


# =============================================================================
#  PROYECTO · FASES I A VII
# =============================================================================
if modo.startswith("Proyecto"):
    with st.sidebar:
        fase = st.radio("Fase", ["Fase I · Recepción y auditoría", "Fase II · Análisis exploratorio",
                                 "Fase III · Supuestos y pruebas de hipótesis", "Fase IV · Preparación del dato",
                                 "Fase V · Torneo de modelos", "Fase VI · Explicabilidad y valor",
                                 "Fase VII · Segmentación y prescripción"])
    banda("Fases I a VII")
    f = fase.split(" ·")[0]
    if f == "Fase I":
        encabezado("¿PODEMOS CONFIAR EN EL DATO?", "Fase I · Recepción y auditoría",
                   "186,743 clientes, cero nulos y cero duplicados. Dos trampas detectadas: el archivo venía ordenado por churn y cinco reglas predicen la fuga al 100 %.")
        kpis([("186,743", "Clientes auditados"), ("0 y 0", "Nulos y duplicados"), ("5", "Reglas al 100 % de churn"), ("94.7 %", "Fuga que explican")])
        barras([r[0] for r in F["reglas"]["r"]], [num(r[1]) for r in F["reglas"]["r"]], [r[1] for r in F["reglas"]["r"]],
               titulo="Clientes que activa cada regla determinista (todos cancelan)")
        tabla(F["acta"], "Acta de recepción")
        tabla(F["dicc"], "Taxonomía de Stevens y validación del cero absoluto")
        tabla(F["fuga"], "Inventario de fuga de información")
    elif f == "Fase II":
        encabezado("¿QUÉ SEPARA A QUIEN SE VA DE QUIEN SE QUEDA?", "Fase II · Análisis exploratorio",
                   "El contrato mensual cancela al 100 %, las mujeres 34 % contra 20 % de los hombres, y las llamadas a soporte son la señal más fuerte. El plan contratado no hace diferencia.")
        kpis([("25.4 %", "Tasa base de churn"), ("0.63", "Asociación de llamadas a soporte"), ("34.1 %", "Churn de mujeres"), ("35.3 %", "Churn de usuarios fantasma")])
        a = F["asoc"]["r"]
        barras([r[0] for r in a], [abs(num(r[2])) for r in a], [r[2] for r in a], titulo="Asociación de cada variable con el churn")
        tabla(F["momentos"], "Cuatro momentos de las variables numéricas")
        tabla(F["tasas"], "Tasa de churn por segmento con IC 95 %")
    elif f == "Fase III":
        encabezado("¿SE CUMPLEN LOS SUPUESTOS ESTADÍSTICOS?", "Fase III · Supuestos y pruebas de hipótesis",
                   "Ninguna variable es normal (D'Agostino-Pearson), las varianzas difieren (Levene y Bartlett) y Durbin-Watson revela que el archivo venía ordenado. Los valores extremos son señal y no se borran.")
        kpis([("0 de 7", "Variables normales"), ("1.06 → 1.99", "Durbin-Watson al barajar"), ("17,970", "Outliers en llamadas (100 % churn)"), ("1.20", "VIF máximo")])
        tabla(F["supuestos"], "Resumen de supuestos y decisiones")
        for k, t in [("normal", "Normalidad"), ("homo", "Homocedasticidad"), ("indep", "Independencia (Durbin-Watson)"),
                     ("outl", "Outliers por cercos de Tukey"), ("vif", "Multicolinealidad (VIF)"), ("hip", "Contraste de hipótesis")]:
            tabla(F[k], t)
    elif f == "Fase IV":
        encabezado("¿CÓMO SE SUBSANA EL DATO?", "Fase IV · Preparación del dato",
                   "MICE gana el benchmark de imputación y queda dentro del pipeline para resistir archivos con huecos. Yeo-Johnson corrige el sesgo de las llamadas y el escalado iguala el peso de cada variable.")
        kpis([("MICE", "Mejor imputación (RMSE)"), ("1.37 → 0.005", "Sesgo de llamadas con Yeo-Johnson"), ("98.5 % → 14 %", "Peso del gasto antes y después de escalar"), ("51.7 %", "Datos perdidos si se borran filas")])
        im = F["imput"]["r"]
        barras([r[0] for r in im], [num(r[3]) for r in im], [r[3] for r in im], [AZUL if "MICE" in r[0] else GRIS for r in im],
               titulo="Benchmark de imputación: RMSE estandarizado (menor = mejor)")
        tabla(F["imput"], "Detalle del benchmark (RMSE y MAE)")
        tabla(F["escalas"], "Sincronización de escalas")
        tabla(F["yj"], "Lambdas de Yeo-Johnson")
        tabla(F["particion"], "Partición estratificada 80/20")
    elif f == "Fase V":
        encabezado("¿QUÉ MODELO PREDICE MEJOR QUIÉN SE VA?", "Fase V · Torneo de modelos",
                   "Gradient Boosted Trees calibrado gana el torneo de 4 arquitecturas: deja escapar 3 de 9,484 clientes que se iban, contra 2,650 de la regresión logística. Umbral económico: 0.32.")
        kpis([("3", "Clientes que se escapan (GBT)"), ("0.47", "AUC con etiquetas al azar"), ("0.66", "AUC sin las 5 reglas"), ("0.32", "Umbral económico")])
        c = F["costo"]["r"]
        barras([r[0] for r in c], [num(r[3]) for r in c], [r[3] for r in c], [AZUL if r[0].startswith("Gradient") else GRIS for r in c],
               titulo="Clientes que se iban y no se detectaron (falsos negativos)")
        for k, t in [("torneo", "Torneo en el 20 % de prueba"), ("cv", "Validación cruzada estratificada (5 pliegues)"), ("busqueda", "Búsqueda de hiperparámetros"),
                     ("robustez", "Auditoría de robustez"), ("mcnemar", "Pruebas de McNemar"), ("calib", "Calibración"), ("umbral", "Umbral de negocio")]:
            tabla(F[k], t)
    elif f == "Fase VI":
        encabezado("¿POR QUÉ SE VAN Y CUÁNTO CUESTA?", "Fase VI · Explicabilidad y valor",
                   "Las llamadas a soporte explican el 43 % de la decisión del modelo. Hay USD 1.90 M al mes en riesgo (22.2 % del MRR); retener solo a los alertados rinde un ROI de 394 %.")
        kpis([("USD 1.90 M", "Revenue at Risk al mes"), ("22.2 %", "Del MRR"), ("394 %", "ROI con el modelo"), ("6.1 %", "Éxito mínimo para no perder")])
        ip = F["import"]["r"]
        barras([r[0] for r in ip], [num(r[3]) for r in ip], [f"{r[3]} %" for r in ip], [AZUL] * 5 + [GRIS] * (len(ip) - 5),
               titulo="Importancia por permutación (participación %)")
        for k, t in [("monet", "Monetización del riesgo"), ("roi", "ROI por estrategia"), ("sens", "Sensibilidad del ROI"),
                     ("lift", "Lift de los motores"), ("validh", "Validación de hipótesis")]:
            tabla(F[k], t)
    else:
        encabezado("¿QUÉ HACEMOS CON CADA CLIENTE?", "Fase VII · Segmentación y prescripción",
                   "47,421 clientes en Riesgo Crítico reciben una acción de choque según su motor, 26,162 Vulnerables se blindan con contratos y 113,160 Leales se fidelizan.")
        kpis([("47,421", "Riesgo Crítico"), ("26,162", "Vulnerable"), ("113,160", "Leal"), ("432 %", "ROI del blindaje de Vulnerables")])
        barras(["Riesgo Crítico", "Vulnerable", "Leal"], [47421, 26162, 113160], ["47,421 · 25 %", "26,162 · 14 %", "113,160 · 61 %"],
               [AZUL, CIAN, GRIS], titulo="Clientes por nivel de mando")
        tabla(F["tacticas"], "Tácticas por nivel")
        tabla(F["roivul"], "ROI del blindaje de Vulnerables")
        tabla(F["presc"], "Muestra de la prescripción por cliente")

# =============================================================================
#  DIAGNÓSTICO
# =============================================================================
elif modo == "Diagnóstico":
    banda("Diagnóstico · EDA multidimensional y limpieza")
    encabezado("¿QUÉ DICE EL DATO Y CÓMO LO LIMPIAMOS?", "Diagnóstico · EDA multidimensional",
               "Ninguna variable es normal y las varianzas difieren entre quien se va y quien se queda. Elija una variable para ver su distribución separada por resultado.")
    kpis([("186,743", "Clientes"), ("7 + 3", "Numéricas + categóricas"), ("0 de 7", "Variables normales"), ("ρ = 0.50", "Llamadas a soporte vs. churn", True)])
    var = st.selectbox("Variable", list(DG["hist"].keys()))
    h = DG["hist"][var]
    st.markdown(f"<div class='tit'>Distribución de {var}: media {h['media']} · mediana {h['mediana']} · DE {h['de']} · sesgo {h['sesgo']} · curtosis {h['curt']}</div>", unsafe_allow_html=True)
    cen = [(a + b) / 2 for a, b in zip(h["b"][:-1], h["b"][1:])]
    fig = go.Figure([go.Bar(x=cen, y=h["v"], name="Se va", marker_color=AZUL), go.Bar(x=cen, y=h["q"], name="Se queda", marker_color=CIAN, marker_line_color=AZUL, marker_line_width=1)])
    fig.update_layout(barmode="stack")
    estilo(fig, 440).update_layout(showlegend=True, legend=dict(orientation="h", y=1.08, font=dict(size=18)))
    fig.update_xaxes(title_text=f"<b>{var}</b>"); fig.update_yaxes(title_text="<b>Clientes</b>")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    a, b = st.columns(2)
    with a:
        for c, v in DG["cat"].items():
            barras(v["k"], v["tasa"], [f"{x} %" for x in v["tasa"]], [AZUL if x > 50 else CIAN for x in v["tasa"]], titulo=f"Churn por {c}")
    with b:
        sp = DG["spear"]; iy = sp["c"].index("Churn")
        pares = sorted([(c, sp["m"][i][iy]) for i, c in enumerate(sp["c"]) if c != "Churn"], key=lambda x: -abs(x[1]))
        barras([p[0] for p in pares], [abs(p[1]) for p in pares], [f"{p[1]:.2f}" for p in pares], [AZUL if p[1] > 0 else CIAN for p in pares],
               titulo="Correlación de Spearman con el churn")
        hm = go.Figure(go.Heatmap(z=sp["m"], x=sp["c"], y=sp["c"], colorscale=[[0, CIAN], [0.5, "white"], [1, AZUL]], zmin=-1, zmax=1,
                                  text=[[f"{v:.2f}" for v in r] for r in sp["m"]], texttemplate="<b>%{text}</b>", textfont=dict(size=14), showscale=False, xgap=2, ygap=2))
        hm.update_yaxes(autorange="reversed")
        st.markdown("<div class='tit'>Mapa de calor de Spearman</div>", unsafe_allow_html=True)
        st.plotly_chart(estilo(hm, 520), width="stretch", config={"displayModeBar": False})
    tabla({"c": ["Paso", "Técnica", "Por qué"], "r": [
        ["Integridad", "Huella SHA-256, 0 nulos, 0 duplicados", "Trazabilidad del dato en todas las fases"],
        ["Partición", "80/20 estratificada, semilla 42", "Durbin-Watson 1.06: el archivo venía ordenado por churn"],
        ["Imputación", "MICE dentro del pipeline (moda en categóricas)", "Ganó el benchmark; resiste archivos con huecos"],
        ["Outliers", "Se conservan (cercos de Tukey)", "Más de 6 llamadas = 100 % churn: son señal, no error"],
        ["Transformación", "Yeo-Johnson en llamadas a soporte", "Sesgo de 1.37 a 0.005, acepta ceros"],
        ["Escalado", "Z-score en todas las numéricas", "El gasto pesaba 98.5 % de la distancia por estar en dólares"],
        ["Codificación", "Ordinal (plan, contrato) y one-hot N−1 (género)", "Evita la trampa de la variable ficticia"]]}, "Limpieza y preparación aplicadas")

# =============================================================================
#  BENCHMARK
# =============================================================================
elif modo == "Benchmark de modelos":
    banda("Benchmark · comparativa de modelos")
    encabezado("¿QUÉ MODELO PREDICE MEJOR QUIÉN SE VA?", "Benchmark · Torneo en el 20 % no visto",
               "Cuatro arquitecturas con el mismo pipeline, búsqueda de hiperparámetros y validación cruzada estratificada. Se eligió por recall y AUC-ROC: cada cliente que se escapa (falso negativo) cuesta USD 154 de margen anual.")
    colores = {"Regresión logística": GRIS, "SVM (RBF)": "#6f8fb8", "Random Forest": "#00B8D9", "Gradient Boosted Trees": CIAN, "GBT calibrado (modelo congelado)": AZUL}
    roc = go.Figure()
    for mo in B["modelos"]:
        x, y = zip(*mo["roc"])
        roc.add_trace(go.Scatter(x=x, y=y, mode="lines", name=f"{mo['nombre']} · AUC {mo['auc']:.4f}",
                                 line=dict(color=colores[mo["nombre"]], width=5 if "congelado" in mo["nombre"] else 3)))
    roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Azar", line=dict(color="#bbb", dash="dash")))
    estilo(roc, 520).update_layout(showlegend=True, legend=dict(orientation="h", y=-0.25, font=dict(size=15)))
    roc.update_xaxes(title_text="<b>Tasa de falsos positivos</b>", range=[0, 1]); roc.update_yaxes(title_text="<b>Recall (TPR)</b>", range=[0, 1.02])
    st.markdown("<div class='tit'>Curvas ROC (37,349 clientes de prueba)</div>", unsafe_allow_html=True)
    st.plotly_chart(roc, width="stretch", config={"displayModeBar": False})
    a, b = st.columns([1, 1.2])
    nombres = [mo["nombre"] for mo in B["modelos"]]
    sel = a.selectbox("Modelo", nombres, index=len(nombres) - 1)
    mo = B["modelos"][nombres.index(sel)]
    thr = b.slider("Umbral de decisión", 0.01, 0.99, float(mo["umbral"]), 0.01)
    vp, fp, fn, vn = mo["cm"][int(round(thr * 100)) - 1]
    rec, pre = vp / (vp + fn), (vp / (vp + fp) if vp + fp else 0)
    acc = (vp + vn) / (vp + fp + fn + vn); f1 = 2 * pre * rec / (pre + rec) if pre + rec else 0
    a, b = st.columns(2)
    cmf = go.Figure(go.Heatmap(z=[[vp, fn], [fp, vn]], x=["<b>Predice: se va</b>", "<b>Predice: se queda</b>"], y=["<b>Real: se va</b>", "<b>Real: se queda</b>"],
                               colorscale=[[0, "#eef2f8"], [1, AZUL]], showscale=False, xgap=4, ygap=4,
                               text=[[f"VP<br>{vp:,}", f"FN (se escapan)<br>{fn:,}"], [f"FP<br>{fp:,}", f"VN<br>{vn:,}"]], texttemplate="<b>%{text}</b>", textfont=dict(size=22)))
    cmf.update_yaxes(autorange="reversed")
    with a:
        st.markdown("<div class='tit'>Matriz de confusión</div>", unsafe_allow_html=True)
        st.plotly_chart(estilo(cmf, 380), width="stretch", config={"displayModeBar": False})
    with b:
        barras(["Recall", "Precision", "Accuracy", "F1", "AUC-ROC"], [rec, pre, acc, f1, mo["auc"]],
               [f"{rec:.4f}", f"{pre:.4f}", f"{acc:.4f}", f"{f1:.4f}", f"{mo['auc']:.4f}"], [AZUL, CIAN, GRIS, GRIS, AZUL], titulo="Métricas con este umbral")
        st.markdown(f"<div class='ficha'><b>Impacto en el P&L:</b> los {fn:,} clientes que se escapan cuestan USD {fn*154.37:,.0f} de margen anual; "
                    f"las {fp:,} llamadas innecesarias cuestan USD {fp*17:,.0f}.</div>", unsafe_allow_html=True)
    tabla(F["torneo"], "Resultados del torneo (umbral 0.50; SVM: frontera de decisión)")
    tabla(F["costo"], "Costo de los falsos negativos por modelo")

# =============================================================================
#  MOTOR PRESCRIPTIVO
# =============================================================================
elif modo.startswith("Motor"):
    banda("Motor prescriptivo · simulador")
    encabezado("¿QUÉ PASA SI CAMBIAMOS LAS CONDICIONES DEL CLIENTE?", "Motor prescriptivo · Simulador de probabilidad y CLV",
               "Ajuste el perfil, el segmento o el descuento: el modelo congelado recalcula al instante la probabilidad de que el cliente se quede y su valor de vida proyectado.")
    PRE = {"Cliente en Riesgo Crítico (C-000001348)": dict(Age=46, Gender="Female", Tenure=1, **{"Usage Frequency": 10, "Support Calls": 10, "Payment Delay": 29, "Subscription Type": "Standard", "Contract Length": "Quarterly", "Total Spend": 932, "Last Interaction": 17}),
           "Cliente Vulnerable (5 llamadas a soporte)": dict(Age=38, Gender="Male", Tenure=30, **{"Usage Frequency": 16, "Support Calls": 5, "Payment Delay": 12, "Subscription Type": "Standard", "Contract Length": "Annual", "Total Spend": 700, "Last Interaction": 14}),
           "Cliente Leal típico": dict(Age=35, Gender="Male", Tenure=40, **{"Usage Frequency": 22, "Support Calls": 1, "Payment Delay": 8, "Subscription Type": "Basic", "Contract Length": "Annual", "Total Spend": 760, "Last Interaction": 10})}
    perfil = st.selectbox("Partir de un perfil (segmento)", list(PRE))
    p0 = PRE[perfil]
    izq, der = st.columns([1, 1.15])
    with izq:
        st.markdown("<div class='tit'>Perfil del cliente</div>", unsafe_allow_html=True)
        x = {}
        c1, c2 = st.columns(2)
        rang = {"Age": (18, 65), "Tenure": (1, 60), "Usage Frequency": (1, 30), "Support Calls": (0, 10), "Payment Delay": (0, 30), "Total Spend": (100, 1000), "Last Interaction": (1, 30)}
        for i, v in enumerate(m.NUMERICAS):
            x[v] = (c1 if i % 2 == 0 else c2).slider(v, rang[v][0], rang[v][1], int(p0[v]), key=f"{perfil}-{v}")
        for i, v in enumerate(m.CATEGORIAS):
            x[v] = (c1 if i % 2 == 0 else c2).selectbox(v, m.CATEGORIAS[v], index=m.CATEGORIAS[v].index(p0[v]), key=f"{perfil}-{v}")
        st.markdown("<div class='tit'>Palancas comerciales</div>", unsafe_allow_html=True)
        desc = st.slider("Descuento en el precio (%)", 0, 30, 0) / 100
        exi = st.slider("Éxito esperado de la retención (%)", 5, 60, 30, 5) / 100
        inc = st.slider("Incentivo por cliente (USD)", 0, 50, 15, 5)
    base, _ = m.puntuar(m.preparar(pd.DataFrame([p0]))[0], modelo())
    r, _ = m.puntuar(m.preparar(pd.DataFrame([x]))[0], modelo())
    r, base = r.iloc[0], base.iloc[0]
    p = float(r["prob_fuga"]); ltv = float(r["ltv_sano"])
    clv_sin = ltv * (1 - p); p_con = p * (1 - exi)
    accion = r["Nivel"] != "Leal"
    clv_con = ltv * (1 - desc) * (1 - p_con) - (inc + m.COSTO_CONTACTO if accion else 0)
    with der:
        kpis([(f"{1-p:.1%}", "Probabilidad de quedarse"), (r["Veredicto"], "Veredicto (umbral 0.32)", True)])
        kpis([(f"USD {clv_con:,.0f}", "CLV proyectado con la acción", True), (f"{(p-float(base['prob_fuga']))*100:+.1f} pts", "Cambio vs. perfil inicial")])
        g = go.Figure(go.Bar(x=[p * 100], y=["<b>Fuga</b>"], orientation="h", marker_color=AZUL if p >= 0.32 else CIAN, text=[f"<b>{p:.1%}</b>"], textposition="outside", textfont=dict(size=22), cliponaxis=False))
        g.add_vline(x=32, line_dash="dash", line_color=ROJO, line_width=3)
        g.update_xaxes(range=[0, 115], title_text="<b>Probabilidad de fuga (%) · línea roja = umbral 0.32</b>")
        st.plotly_chart(estilo(g, 170), width="stretch", config={"displayModeBar": False})
        st.markdown(f"<div class='ficha'><b>Nivel:</b> {r['Nivel']} · <b>Motivo:</b> {r['Motivo']}<br><b>Táctica:</b> {r['Táctica']}<br><b>Canal:</b> {r['Canal']}<br>"
                    f"<span class='nota'>ARPU USD {r['arpu']:,.2f}/mes · Revenue at Risk USD {r['riesgo_mes']:,.2f}/mes · motores activos {int(r['motores_activos'])} de 5</span></div>", unsafe_allow_html=True)
        barras(["Valor de vida sano", "CLV esperado sin acción", "CLV esperado con la acción"], [ltv, max(clv_sin, 0.01), max(clv_con, 0.01)],
               [f"USD {ltv:,.0f}", f"USD {clv_sin:,.0f}", f"USD {clv_con:,.0f}"], [GRIS, CIAN, AZUL], titulo="Valor de vida proyectado (36 meses)")
        st.caption(f"CLV sin acción = valor sano × (1 − p). Con la acción la probabilidad baja a {p_con:.1%} (p × (1 − éxito)), el precio baja {desc:.0%} y se descuentan el incentivo y USD 2 de contacto. "
                   "El modelo no usa el precio como variable: el descuento cambia el valor, no la probabilidad. Pruebe a bajar las llamadas a 5 o pasar el contrato a Annual.")

# =============================================================================
#  BLIND TEST
# =============================================================================
else:
    banda("Blind test · datos no vistos")
    encabezado("¿EL MODELO GENERALIZA A DATOS QUE NUNCA VIO?", "Blind test · Carga dinámica de datos nuevos",
               "Suba un CSV o Excel, con o sin la columna Churn. El modelo congelado no se reentrena: se aplica tal cual, con el mismo pipeline y los parámetros del entrenamiento.")
    subido = st.file_uploader("Archivo de clientes (CSV o Excel)", type=["csv", "xlsx", "xls"])
    if subido is None and st.button("Probar con el archivo de ejemplo (5,000 clientes sin Churn)"):
        st.session_state["demo"] = True
    if subido is not None:
        contenido, nombre = subido.getvalue(), subido.name
    elif st.session_state.get("demo"):
        contenido, nombre = m.buscar("ejemplo_archivo_ciego.csv").read_bytes(), "ejemplo_archivo_ciego.csv"
    else:
        st.info("Suba el archivo del docente para ver la predicción y el impacto financiero en tiempo real.")
        st.stop()

    @st.cache_data(show_spinner="Aplicando el modelo congelado a cada cliente...")
    def procesar(cont, nom):
        crudo = m.leer_archivo(io.BytesIO(cont), nom)
        df, faltan = m.preparar(crudo)
        nulos = pd.DataFrame({"Variable": m.ESPERADAS, "Nulos imputados": [int(df[c].isna().sum()) for c in m.ESPERADAS]})
        pun, reglas = m.puntuar(df, modelo())
        return pun, reglas, faltan, nulos

    df, reglas, faltan, nulos = procesar(contenido, nombre)
    n, al = len(df), int(df["alerta"].sum())
    mrr, rar = float(df["arpu"].sum()), float(df["riesgo_mes"].sum())
    con, tod, eq = m.evaluar(df, 0.30, 15, df["alerta"] == 1), m.evaluar(df, 0.30, 15), m.equilibrio(df)
    st.markdown(f"<div class='nota'>✓ Modelo verificado con su huella SHA-256 · archivo <b>{nombre}</b> · {n:,} clientes</div>", unsafe_allow_html=True)
    kpis([(f"{n:,}", "Clientes"), (f"{al:,} ({al/n:.1%})", "Se van (p ≥ 0.32)"), (usd(rar), f"Revenue at Risk / mes · {rar/mrr:.1%} del MRR"), (f"{con['roi']:.0%}", "ROI con el modelo")])
    if faltan:
        st.warning(f"Columnas ausentes, imputadas por el pipeline: {', '.join(faltan)}")
    est = m.estabilidad(df)
    if not (est["Lectura"] == "Estable").all():
        st.warning("La base nueva no se parece a la de entrenamiento en alguna variable (ver estabilidad): interprete con cautela.")
    t1, t2, t3, t4 = st.tabs(["Validación y estabilidad", "Motores y dinero", "Niveles y prescripción", "Calidad del archivo"])
    with t1:
        tiene = "Churn" in df.columns and df["Churn"].notna().any()
        if tiene:
            from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score
            y = df["Churn"].dropna(); pp = df.loc[y.index]
            vn, fp, fn, vp = confusion_matrix(y, pp["alerta"], labels=[0, 1]).ravel()
            auc = roc_auc_score(y, pp["prob_fuga"]) if y.nunique() > 1 else float("nan")
            rec = recall_score(y, pp["alerta"], zero_division=0)
            kpis([(f"{auc:.4f}", "AUC-ROC (prueba: 1.0000)"), (f"{rec:.4f}", "Recall (prueba: 1.0000)", True),
                  (f"{precision_score(y, pp['alerta'], zero_division=0):.4f}", "Precision"), (f"{fn:,}", "Se iban y no se detectaron (FN)", True)])
            desv = max(abs(1 - auc), abs(1 - rec))
            (st.success if desv <= 0.05 else st.error)(
                f"Desviación frente al entrenamiento: {desv:.2%} → " + ("dentro del 5 % permitido: el modelo generaliza." if desv <= 0.05 else "supera el 5 %: el desempeño cae en estos datos."))
            st.caption(f"Matriz de confusión (umbral 0.32): VP {vp:,} · FP {fp:,} · FN {fn:,} · VN {vn:,}.")
        else:
            st.info("El archivo no trae Churn: se muestra la predicción. La validación aparece automáticamente si el archivo incluye la columna.")
        st.markdown(f"<div class='nota'>Coincidencia del modelo con las 5 reglas: <b>{((df['motores_activos'] > 0).astype(int) == df['alerta']).mean():.1%}</b></div>", unsafe_allow_html=True)
        st.dataframe(est, hide_index=True, width="stretch")
    with t2:
        mot = df.loc[df["alerta"] == 1, "motor_principal"].value_counts()
        if len(mot):
            barras(mot.index.tolist(), mot.values.tolist(), [f"{v:,} · {v/mot.sum():.0%}" for v in mot.values], [CIAN] * len(mot), titulo="Motor principal de los que se van")
        tabla({"c": ["Estrategia", "Clientes", "Margen rescatado 12 m", "Costo", "Neto", "ROI"],
               "r": [["Llamar a todos", f"{tod['clientes']:,}", usd(tod['beneficio']), usd(tod['costo']), usd(tod['neto']), f"{tod['roi']:.0%}"],
                     ["Solo alertados por el modelo", f"{con['clientes']:,}", usd(con['beneficio']), usd(con['costo']), usd(con['neto']), f"{con['roi']:.0%}"]]},
              "Estrategias de retención (éxito 30 %, incentivo USD 15)")
        st.caption(f"LTV en riesgo: {usd(float(df['ltv_riesgo'].sum()))} · éxito mínimo para no perder: {eq:.1%} · costo fijo prorrateado al tamaño del archivo.")
    with t3:
        res = df.groupby("Nivel").size().reindex(m.NIVELES).fillna(0)
        barras(m.NIVELES, res.tolist(), [f"{int(v):,} · {v/n:.0%}" for v in res], [AZUL, CIAN, GRIS], titulo="Clientes por nivel de mando")
        cid = st.text_input("Buscar CustomerID")
        if cid:
            fila = df[df["CustomerID"].str.upper() == cid.strip().upper()]
            if fila.empty:
                st.error("No se encontró ese CustomerID.")
            else:
                r = fila.iloc[0]
                st.markdown(f"<div class='ficha'><b>{r['CustomerID']}</b> · <b>{r['Veredicto']}</b> · {r['Nivel']} (prioridad {r['Prioridad']:,})<br>"
                            f"Probabilidad {r['prob_fuga']:.2f} · motivo: {r['Motivo']}<br><b>Táctica:</b> {r['Táctica']} · <b>Canal:</b> {r['Canal']}</div>", unsafe_allow_html=True)
        cols = ["CustomerID", "Veredicto", "Nivel", "Prioridad", "prob_fuga", "Motivo", "Táctica", "Canal", "arpu", "riesgo_mes", "ltv_riesgo"]
        pres = df[cols].sort_values(["Nivel", "Prioridad"])
        st.dataframe(pres.head(1000), hide_index=True, width="stretch", height=420)
        st.download_button("⬇️ Descargar la prescripción completa (CSV)", pres.to_csv(index=False).encode("utf-8-sig"), "prescripcion_blind_test.csv", "text/csv")
    with t4:
        st.dataframe(nulos, hide_index=True, width="stretch")
        st.caption("Nulos: MICE en numéricas y moda en categóricas; categorías desconocidas se tratan como nulas.")

st.caption("UNITEC · Maestría en Analítica de Negocios · AN74202 · Sección 10402 · Mario Roberto Escoto Diaz · Ashley Darlene Serrano Pineda · Raúl Ignacio Meza Castillo")
