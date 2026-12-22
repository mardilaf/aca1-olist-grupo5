"""
ACA 1 · Aprendizaje Automático (CUN)
App de Streamlit: predicción de insatisfacción del cliente (reseña <= 2★) en Olist
con 3 modelos: Regresión Logística, LightGBM y red neuronal MLP.

Ejecutar:  streamlit run app.py
"""
import json
from datetime import date, time as dtime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from src.features import ALL_FEATURES, CATEGORICAL, FEATURE_LABELS, add_derived

BASE = Path(__file__).parent

# Formato numérico en español: coma decimal y espacio como separador de miles
pio.templates["es"] = go.layout.Template(layout=dict(separators=", "))
pio.templates.default = "plotly+es"


def num(v, d=2):
    return f"{v:,.{d}f}".replace(",", " ").replace(".", ",")


def pct(v, d=1):
    return f"{v * 100:.{d}f} %".replace(".", ",")


def entero(v):
    return f"{v:,.0f}".replace(",", " ")
COLORS = {"Regresión Logística": "#3B5BA9", "LightGBM": "#1A9E8F", "MLP": "#9E0142"}
GRAY, INK = "#C9CDD6", "#2B2F36"
MODEL_FILES = {"Regresión Logística": "logreg.joblib", "LightGBM": "lightgbm.joblib", "MLP": "mlp.joblib"}

st.set_page_config(page_title="Olist · Riesgo de insatisfacción", page_icon="📦", layout="wide")
st.markdown(
    """<style>
    html, body, [class*="css"] {font-family: 'Inter', sans-serif;}
    .card {border:1px solid #E3E6EC; border-radius:10px; padding:14px 16px; background:#FFFFFF;}
    .card h4 {margin:0 0 4px 0; font-size:0.95rem; color:#2B2F36;}
    .big {font-size:2.0rem; font-weight:700; color:#2B2F36; line-height:1.1;}
    .tag {display:inline-block; padding:2px 10px; border-radius:12px; font-size:0.8rem; font-weight:600;}
    .risk {background:#FBE8EE; color:#9E0142;} .ok {background:#E4F4F1; color:#126E64;}
    .muted {color:#6B7280; font-size:0.82rem;}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_models():
    return {n: joblib.load(BASE / "models" / f) for n, f in MODEL_FILES.items()}


@st.cache_data
def load_meta():
    with open(BASE / "models" / "metadata.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_sample():
    return pd.read_csv(BASE / "models" / "sample_test_orders.csv")


models, meta, sample = load_models(), load_meta(), load_sample()
thr = meta["thresholds"]
D, CATS = meta["defaults"], meta["categories"]


def predict_all(X: pd.DataFrame) -> dict:
    return {n: float(m.predict_proba(X[ALL_FEATURES])[:, 1][0]) for n, m in models.items()}


def explain_lgb(X: pd.DataFrame, top: int = 7) -> pd.Series:
    """Contribuciones TreeSHAP de LightGBM (log-odds) agrupadas por variable original."""
    pipe = models["LightGBM"]
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    contrib = clf.booster_.predict(prep.transform(X[ALL_FEATURES]), pred_contrib=True)[0][:-1]
    names = prep.get_feature_names_out()

    def base(n):
        for c in CATEGORICAL:
            if n.startswith(c + "_"):
                return c
        return n
    s_ = pd.Series(contrib, index=[base(n) for n in names]).groupby(level=0).sum()
    return s_.reindex(s_.abs().sort_values(ascending=False).index).head(top)


def explain_chart(X: pd.DataFrame):
    e = explain_lgb(X)[::-1]
    fig = go.Figure(go.Bar(
        x=e.values, y=[FEATURE_LABELS.get(i, i) for i in e.index], orientation="h",
        marker_color=[COLORS["MLP"] if v > 0 else COLORS["LightGBM"] for v in e.values],
        hovertemplate="%{y}: %{x:+.2f} log-odds<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=INK, width=1))
    fig.update_layout(height=290, margin=dict(l=10, r=10, t=36, b=10), plot_bgcolor="white",
                      title=dict(text="¿Por qué este score? Contribución de cada variable (LightGBM · TreeSHAP)",
                                 font=dict(size=13)),
                      xaxis=dict(title="← reduce el riesgo · aumenta el riesgo →", gridcolor="#ECEEF2"))
    return fig


def model_cards(scores: dict):
    cols = st.columns(3)
    for col, (name, p) in zip(cols, scores.items()):
        risky = p >= thr[name]
        tag = '<span class="tag risk">⚠ Riesgo de mala reseña</span>' if risky else '<span class="tag ok">✓ Probablemente satisfecho</span>'
        col.markdown(
            f"""<div class="card" style="border-top:4px solid {COLORS[name]}">
            <h4>{name}</h4><div class="big">{pct(p, 0)}</div>
            <div class="muted">score de riesgo · umbral de decisión {num(thr[name])}</div>
            <div style="margin-top:8px">{tag}</div></div>""",
            unsafe_allow_html=True,
        )


def score_chart(scores: dict):
    names = list(scores)
    fig = go.Figure()
    fig.add_bar(y=names, x=[scores[n] for n in names], orientation="h",
                marker_color=[COLORS[n] for n in names], width=0.5,
                hovertemplate="%{y}<br>score: %{x:.1%}<extra></extra>")
    for i, n in enumerate(names):
        fig.add_shape(type="line", x0=thr[n], x1=thr[n], y0=i - 0.38, y1=i + 0.38, line=dict(color=INK, width=2))
    fig.update_layout(height=200, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
                      title=dict(text="Score vs. umbral de decisión (línea negra)", font=dict(size=13)),
                      xaxis=dict(range=[0, 1], tickformat=".0%", gridcolor="#ECEEF2"), showlegend=False)
    return fig


# ---------------------------------------------------------------------------
st.title("📦 ¿Este cliente dejará una mala reseña?")
st.caption("Predicción de insatisfacción (reseña ≤ 2★) al momento de la entrega · Olist Brazilian E-Commerce · "
           "3 modelos: Regresión Logística, LightGBM y red neuronal MLP")

tab_sim, tab_real, tab_cmp, tab_info = st.tabs(
    ["🔮 Simulador", "📦 Pedido real (prueba)", "📊 Comparativa de modelos", "ℹ️ Proyecto"]
)

# ---------------------------------------------------------------- Simulador
with tab_sim:
    left, right = st.columns([1, 1.35], gap="large")
    with left:
        st.subheader("Datos del pedido")
        with st.expander("🚚 Logística", expanded=True):
            estimated = st.slider("Días prometidos al cliente (compra → fecha estimada)", 2, 60, int(round(D["estimated_days"])))
            carrier = st.slider("Días hasta entregar a la transportadora", 0.0, 30.0, float(round(D["carrier_days"], 1)), 0.5)
            shipping = st.slider("Días en tránsito (transportadora → cliente)", 0.0, 60.0, float(round(D["shipping_days"], 1)), 0.5)
            delivery = carrier + shipping
            delay = delivery - estimated
            st.markdown(f"**Entrega real:** {num(delivery, 1)} días · **Retraso vs. promesa:** "
                        f"{'🔴 +' if delay > 0 else '🟢 '}{num(delay, 1)} días")
        with st.expander("🛒 Pedido y pago", expanded=True):
            c1, c2 = st.columns(2)
            n_items = c1.number_input("N.º de ítems", 1, 21, 1)
            n_sellers = c2.number_input("N.º de vendedores", 1, 5, 1)
            price = c1.number_input("Valor productos (BRL)", 1.0, 10000.0, float(D["total_price"]), 10.0)
            freight = c2.number_input("Valor flete (BRL)", 0.0, 1000.0, float(D["total_freight"]), 1.0)
            pay_type = c1.selectbox("Medio de pago", CATS["payment_type"], index=CATS["payment_type"].index(D["payment_type"]))
            installments = c2.slider("Cuotas", 1, 24, int(D["payment_installments"]))
        with st.expander("📍 Producto, vendedor y geografía"):
            c1, c2 = st.columns(2)
            category = c1.selectbox("Categoría", CATS["category"], index=CATS["category"].index(D["category"]))
            weight = c2.number_input("Peso total (g)", 0.0, 100000.0, float(D["product_weight_g"]), 100.0)
            cust_state = c1.selectbox("Estado del cliente", CATS["customer_state"], index=CATS["customer_state"].index(D["customer_state"]))
            sell_state = c2.selectbox("Estado del vendedor", CATS["seller_state"], index=CATS["seller_state"].index(D["seller_state"]))
            distance = c1.slider("Distancia cliente-vendedor (km)", 0, 4000, int(D["distance_km"]), 10)
            photos = c2.slider("Fotos del producto", 1, 20, int(D["product_photos_qty"]))
            seller_orders = c1.slider("Pedidos históricos del vendedor", 1, 2000, int(D["seller_n_orders"]))
            pdate = c2.date_input("Fecha de compra", date(2018, 6, 15))
            phour = c2.time_input("Hora de compra", dtime(15, 0))

    row = dict(D)
    row.update({
        "estimated_days": estimated, "carrier_days": carrier, "shipping_days": shipping,
        "delivery_days": delivery, "n_items": n_items, "n_sellers": n_sellers,
        "n_products": n_items, "total_price": price, "total_freight": freight,
        "payment_value": price + freight, "payment_type": pay_type,
        "payment_installments": installments, "category": category,
        "product_weight_g": weight, "product_volume_cm3": D["product_volume_cm3"] * max(weight, 1) / D["product_weight_g"],
        "customer_state": cust_state, "seller_state": sell_state, "distance_km": distance,
        "product_photos_qty": photos, "seller_n_orders": seller_orders,
        "purchase_hour": phour.hour, "purchase_weekday": pdate.weekday(), "purchase_month": pdate.month,
    })
    X = add_derived(pd.DataFrame([row]))
    scores = predict_all(X)

    with right:
        st.subheader("Predicción de los 3 modelos")
        model_cards(scores)
        st.plotly_chart(score_chart(scores), use_container_width=True)
        n_alert = sum(scores[n] >= thr[n] for n in scores)
        if n_alert >= 2:
            st.error(f"**{n_alert} de 3 modelos** alertan riesgo. Acción CRM sugerida: contactar al cliente "
                     "antes de que califique (explicar el retraso, ofrecer cupón o seguimiento).")
        else:
            st.success(f"**{n_alert} de 3 modelos** alertan riesgo. No se requiere contacto proactivo.")

        st.plotly_chart(explain_chart(X), use_container_width=True)

        st.markdown("##### ¿Cómo cambia el riesgo si el pedido se retrasa?")
        grid = np.arange(-20, 21, 1)
        Xg = pd.concat([X] * len(grid), ignore_index=True)
        Xg["shipping_days"] = np.clip(estimated + grid - carrier, 0, None)
        Xg["delivery_days"] = Xg["carrier_days"] + Xg["shipping_days"]
        Xg = add_derived(Xg)
        fig = go.Figure()
        for n, m in models.items():
            fig.add_scatter(x=Xg["delay_days"], y=m.predict_proba(Xg[ALL_FEATURES])[:, 1], mode="lines",
                            name=n, line=dict(color=COLORS[n], width=2),
                            hovertemplate=n + "<br>retraso %{x:.0f} d · score %{y:.1%}<extra></extra>")
        fig.add_vline(x=delay, line=dict(color=GRAY, dash="dash"), annotation_text="pedido actual")
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                          hovermode="x unified", legend=dict(orientation="h", y=1.12),
                          xaxis=dict(title="Retraso vs. fecha prometida (días)", gridcolor="#ECEEF2", zeroline=True),
                          yaxis=dict(title="Score de riesgo", tickformat=".0%", gridcolor="#ECEEF2", range=[0, 1]))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Los scores de Regresión Logística y LightGBM se entrenaron con pesos balanceados, por eso "
                   "tienden a ser altos; compáralos con su umbral. La MLP está mejor calibrada (Brier 0,089).")

# ---------------------------------------------------------------- Pedido real
with tab_real:
    st.subheader("Probar con un pedido real del conjunto de prueba")
    st.caption("Pedidos que los modelos nunca vieron durante el entrenamiento, con su calificación real.")
    c1, c2 = st.columns([1, 3])
    filtro = c1.radio("Mostrar", ["Cualquiera", "Solo insatisfechos reales", "Solo satisfechos reales"])
    pool = sample if filtro == "Cualquiera" else sample[sample.target == (1 if "insatisfechos" in filtro else 0)]
    if "idx" not in st.session_state or st.session_state.get("filtro") != filtro:
        st.session_state.idx, st.session_state.filtro = int(pool.sample(1).index[0]), filtro
    if c1.button("🎲 Otro pedido al azar"):
        st.session_state.idx = int(pool.sample(1).index[0])
    o = sample.loc[[st.session_state.idx]]
    sc = predict_all(o)
    with c2:
        stars = "★" * int(o.review_score.iloc[0]) + "☆" * (5 - int(o.review_score.iloc[0]))
        st.markdown(f"**Pedido** `{o.order_id.iloc[0]}` · **Reseña real:** {stars} → "
                    f"{'🔴 insatisfecho' if o.target.iloc[0] == 1 else '🟢 satisfecho'}")
        model_cards(sc)
    show = ["delay_days", "delivery_days", "estimated_days", "n_items", "n_sellers", "total_price",
            "total_freight", "category", "customer_state", "seller_state", "distance_km", "payment_type"]
    c1, c2 = st.columns([1, 1.3])
    c1.dataframe(o[show].rename(columns=FEATURE_LABELS).T.rename(columns=lambda _: "valor")["valor"]
                 .map(lambda v: num(v, 1) if isinstance(v, (int, float)) else str(v)).to_frame(),
                 use_container_width=True)
    c2.plotly_chart(explain_chart(o), use_container_width=True)

# ---------------------------------------------------------------- Comparativa
with tab_cmp:
    st.subheader("Evaluación en el conjunto de prueba (14 374 pedidos no vistos)")
    mt = pd.DataFrame(meta["metrics"]).set_index("Modelo")
    st.dataframe(mt[["PR-AUC (AP)", "ROC-AUC", "F1", "Precisión", "Recall", "Especificidad", "Accuracy", "Brier",
                     "Umbral", "Entrenamiento+ajuste (s)"]].rename(columns={"Accuracy": "Exactitud"})
                 .style.format(lambda v: num(v, 3)).highlight_max(
        subset=["PR-AUC (AP)", "ROC-AUC", "F1", "Precisión", "Especificidad", "Exactitud"], color="#E4F4F1"),
                 use_container_width=True)
    st.caption(f"La exactitud es engañosa con clases desbalanceadas: un modelo que siempre predice «satisfecho» "
               f"lograría {pct(1 - meta['base_rate'])}. Por eso la métrica principal es PR-AUC.")
    cv = meta["curves"]
    c1, c2, c3 = st.columns(3)

    def curve_fig(xk, yk, title, xt, yt, diag=None):
        f = go.Figure()
        for n in COLORS:
            f.add_scatter(x=cv[n][xk], y=cv[n][yk], mode="lines", name=n, line=dict(color=COLORS[n], width=2))
        if diag == "diag":
            f.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=GRAY, dash="dash"), name="Aleatorio")
        elif diag is not None:
            f.add_hline(y=diag, line=dict(color=GRAY, dash="dash"))
        f.update_layout(title=title, height=330, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white",
                        legend=dict(orientation="h", y=-0.25), xaxis=dict(title=xt, gridcolor="#ECEEF2"),
                        yaxis=dict(title=yt, gridcolor="#ECEEF2"))
        return f

    c1.plotly_chart(curve_fig("fpr", "tpr", "Curva ROC", "FPR", "TPR", "diag"), use_container_width=True)
    c2.plotly_chart(curve_fig("recall", "precision", "Curva Precisión-Recall", "Recall", "Precisión", meta["base_rate"]),
                    use_container_width=True)
    c3.plotly_chart(curve_fig("gain_x", "gain_y", "Curva de ganancia (CRM)", "% pedidos contactados",
                              "% insatisfechos capturados", "diag"), use_container_width=True)
    best = mt["PR-AUC (AP)"].idxmax()
    st.info(f"**Mejor modelo: {best}.** Contactando al 10 % de pedidos con mayor riesgo se captura el "
            f"{pct(meta['capture'][best]['top 10%'], 0)} de los clientes insatisfechos (aleatorio: 10 %).")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Matrices de confusión")
        for n in COLORS:
            cm = np.array(cv[n]["cm"])
            st.markdown(f"<span style='color:{COLORS[n]}'>■</span> **{n}** · VP {entero(cm[1,1])} · FN {entero(cm[1,0])} · "
                        f"FP {entero(cm[0,1])} · VN {entero(cm[0,0])}", unsafe_allow_html=True)
    with c2:
        fi = pd.Series(meta["feature_importance"]).head(10)[::-1]
        f = go.Figure(go.Bar(x=fi.values, y=[FEATURE_LABELS.get(i, i) for i in fi.index], orientation="h",
                             marker_color=COLORS["LightGBM"], hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
        f.update_layout(title="Importancia de variables (LightGBM)", height=340, plot_bgcolor="white",
                        margin=dict(l=10, r=10, t=40, b=10), xaxis=dict(tickformat=".0%", gridcolor="#ECEEF2"))
        st.plotly_chart(f, use_container_width=True)

# ---------------------------------------------------------------- Proyecto
with tab_info:
    st.subheader("Sobre el proyecto")
    st.markdown(f"""
**CUN · Especialización en Inteligencia Artificial · ESP325 - Aprendizaje Automático - G1 (Docente: Dr. Hamilton Rivera Flor)**

**Grupo 5** · **Integrantes:** María Angélica Ardila Flórez · Steven Alonso Barrera Nieves · Manuela Giraldo Cano · Mario Alejandro Evia Escalante · Maryi Lissethe Rodríguez

**Problema:** anticipar, al momento de la entrega, qué pedidos terminarán con una reseña de 1 o 2 estrellas, para
que el área de CRM actúe antes de que el cliente califique.

**Datos:** Brazilian E-Commerce Public Dataset by Olist: 9 tablas (pedidos, ítems, pagos, reseñas, clientes,
vendedores, productos, traducción de categorías y 1 M de registros de geolocalización), integradas en
**{entero(meta['n_orders'])} pedidos entregados** con 31 variables. Tasa base de insatisfacción: {pct(meta['base_rate'])}.

**Modelos:**
- **Regresión Logística** (L2, C = {num(meta['lr_best_params']['clf__C'])}): línea base interpretable.
- **LightGBM**: ensamble de *gradient boosting* ajustado con búsqueda aleatoria y validación cruzada de 3 folds.
- **MLP** ({meta['mlp_architecture']} neuronas, ReLU, Adam, *early stopping*): red neuronal.

**Partición:** {entero(meta['n_train'])} entrenamiento · {entero(meta['n_val'])} validación (umbral) · {entero(meta['n_test'])} prueba.
""")
    st.subheader("Uso responsable y revisión por región")
    st.markdown("El score es una herramienta de **apoyo** para contactar proactivamente al cliente. **No** debe usarse "
                "para negar servicios, cambiar precios ni priorizar por región. El estado del cliente es un predictor, "
                "por eso se revisó el desempeño de LightGBM por macrorregión en el conjunto de prueba:")
    fr = pd.DataFrame(meta["fairness"]).set_index("region")
    st.dataframe(fr.style.format({"pedidos": entero, "tasa real": pct, "tasa de alerta": pct,
                                  "recall": num, "precisión": num}), use_container_width=True)
    st.caption("La precisión de las alertas es similar entre regiones; el recall es mayor en el Nordeste. "
               "Debe monitorearse periódicamente antes de un despliegue real.")
    st.subheader("Referencias (APA 7)")
    st.markdown("""
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems, 30*.
- Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence, 2*(1), 56-67. https://doi.org/10.1038/s42256-019-0138-9
- Olist. (2018). *Brazilian E-Commerce Public Dataset by Olist* [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830.
""")
