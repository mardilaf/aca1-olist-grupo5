"""
Integración, limpieza e ingeniería de características para el dataset
Brazilian E-Commerce Public Dataset by Olist (9 tablas).

Este módulo lo usan tanto el notebook (entrenamiento) como la app de
Streamlit (inferencia), para que las variables se calculen igual en ambos.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# 1. Descarga y carga de las 9 tablas
# ---------------------------------------------------------------------------
RAW_URL = "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/"
TABLES = {
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "translation": "product_category_name_translation.csv",
}


def download_raw(raw_dir: str | Path = "data/raw") -> None:
    """Descarga las tablas desde el repositorio público oficial de Olist si faltan."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for fname in TABLES.values():
        dest = raw_dir / fname
        if not dest.exists():
            print(f"Descargando {fname} ...")
            urllib.request.urlretrieve(RAW_URL + fname, dest)


def load_raw(raw_dir: str | Path = "data/raw") -> dict[str, pd.DataFrame]:
    raw_dir = Path(raw_dir)
    return {k: pd.read_csv(raw_dir / v) for k, v in TABLES.items()}


# ---------------------------------------------------------------------------
# 2. Integración multi-tabla a nivel de pedido
# ---------------------------------------------------------------------------
TS_COLS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def build_order_dataset(t: dict[str, pd.DataFrame], top_categories: int = 20) -> pd.DataFrame:
    """Une las 9 tablas y devuelve una fila por pedido entregado con su etiqueta."""
    orders = t["orders"].copy()
    for c in TS_COLS:
        orders[c] = pd.to_datetime(orders[c])

    # --- Reseñas: una por pedido (la más reciente) -> etiqueta
    rev = t["reviews"].copy()
    rev["review_answer_timestamp"] = pd.to_datetime(rev["review_answer_timestamp"])
    rev = rev.sort_values("review_answer_timestamp").drop_duplicates("order_id", keep="last")
    rev = rev[["order_id", "review_score"]]

    # --- Productos con categoría en inglés
    prod = t["products"].merge(t["translation"], on="product_category_name", how="left")
    prod["category"] = prod["product_category_name_english"].fillna(
        prod["product_category_name"]
    ).fillna("unknown")
    prod["product_volume_cm3"] = (
        prod["product_length_cm"] * prod["product_height_cm"] * prod["product_width_cm"]
    )

    # --- Ítems + productos + vendedores
    items = t["items"].merge(prod, on="product_id", how="left").merge(
        t["sellers"], on="seller_id", how="left"
    )
    seller_volume = t["items"].groupby("seller_id")["order_id"].nunique().rename("seller_n_orders")
    items = items.merge(seller_volume, on="seller_id", how="left")

    first_item = items.sort_values("order_item_id").drop_duplicates("order_id")
    agg_items = items.groupby("order_id").agg(
        n_items=("order_item_id", "count"),
        n_sellers=("seller_id", "nunique"),
        n_products=("product_id", "nunique"),
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        product_weight_g=("product_weight_g", "sum"),
        product_volume_cm3=("product_volume_cm3", "sum"),
        product_photos_qty=("product_photos_qty", "mean"),
        product_description_length=("product_description_lenght", "mean"),
        seller_n_orders=("seller_n_orders", "max"),
    )
    agg_items = agg_items.join(
        first_item.set_index("order_id")[["category", "seller_state", "seller_zip_code_prefix"]]
    )

    # --- Pagos
    pay = t["payments"]
    main_pay = pay.sort_values("payment_value", ascending=False).drop_duplicates("order_id")
    agg_pay = pay.groupby("order_id").agg(
        payment_installments=("payment_installments", "max"),
        n_payment_methods=("payment_type", "nunique"),
        payment_value=("payment_value", "sum"),
    ).join(main_pay.set_index("order_id")["payment_type"])

    # --- Geolocalización: centroide por prefijo de código postal
    geo = t["geolocation"].groupby("geolocation_zip_code_prefix")[
        ["geolocation_lat", "geolocation_lng"]
    ].mean()

    df = (
        orders.merge(rev, on="order_id", how="inner")
        .merge(t["customers"], on="customer_id", how="left")
        .merge(agg_items, on="order_id", how="left")
        .merge(agg_pay, on="order_id", how="left")
    )
    df = df.merge(
        geo.add_prefix("c_"), left_on="customer_zip_code_prefix", right_index=True, how="left"
    ).merge(
        geo.add_prefix("s_"), left_on="seller_zip_code_prefix", right_index=True, how="left"
    )
    df["distance_km"] = haversine_km(
        df["c_geolocation_lat"], df["c_geolocation_lng"],
        df["s_geolocation_lat"], df["s_geolocation_lng"],
    )

    # --- Variables temporales y logísticas (en días / horas)
    p = df["order_purchase_timestamp"]
    day = pd.Timedelta(days=1)
    df["approval_hours"] = (df["order_approved_at"] - p) / pd.Timedelta(hours=1)
    df["carrier_days"] = (df["order_delivered_carrier_date"] - p) / day
    df["shipping_days"] = (df["order_delivered_customer_date"] - df["order_delivered_carrier_date"]) / day
    df["estimated_days"] = (df["order_estimated_delivery_date"] - p) / day
    df["delivery_days"] = (df["order_delivered_customer_date"] - p) / day
    # Inconsistencias de registro: tiempos negativos -> faltante (se imputan luego)
    for c in ["approval_hours", "carrier_days", "shipping_days"]:
        df.loc[df[c] < 0, c] = np.nan
    df["purchase_hour"] = p.dt.hour
    df["purchase_weekday"] = p.dt.weekday
    df["purchase_month"] = p.dt.month

    # --- Limpieza: solo pedidos entregados con fecha de entrega y ítems
    df = df[(df["order_status"] == "delivered")]
    df = df.dropna(subset=["order_delivered_customer_date", "n_items"])

    # --- Categorías poco frecuentes -> "other"
    top = df["category"].value_counts().nlargest(top_categories).index
    df["category"] = df["category"].where(df["category"].isin(top), "other")

    df = add_derived(df)
    df["target"] = (df["review_score"] <= 2).astype(int)
    keep = ["order_id", "order_purchase_timestamp", "review_score", "target"] + ALL_FEATURES
    return df[keep].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Variables derivadas (se usan también en la app)
# ---------------------------------------------------------------------------
def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["delay_days"] = df["delivery_days"] - df["estimated_days"]
    df["is_late"] = (df["delay_days"] > 0).astype(int)
    df["freight_ratio"] = df["total_freight"] / (df["total_price"] + df["total_freight"]).replace(0, np.nan)
    df["same_state"] = (df["customer_state"] == df["seller_state"]).astype(int)
    df["multi_seller"] = (df["n_sellers"] > 1).astype(int)
    return df


# ---------------------------------------------------------------------------
# 4. Definición de variables y preprocesamiento
# ---------------------------------------------------------------------------
SKEWED = [  # se transforman con log1p para los modelos lineal y neuronal
    "total_price", "total_freight", "payment_value", "product_weight_g",
    "product_volume_cm3", "distance_km", "seller_n_orders", "approval_hours",
    "product_description_length",
]
NUMERIC = [
    "n_items", "n_sellers", "n_products", "payment_installments", "n_payment_methods",
    "product_photos_qty", "carrier_days", "shipping_days", "estimated_days",
    "delivery_days", "delay_days", "freight_ratio", "purchase_hour",
    "purchase_weekday", "purchase_month",
]
BINARY = ["is_late", "same_state", "multi_seller"]
CATEGORICAL = ["category", "payment_type", "customer_state", "seller_state"]
ALL_FEATURES = SKEWED + NUMERIC + BINARY + CATEGORICAL

FEATURE_LABELS = {
    "total_price": "Valor de productos (BRL)", "total_freight": "Valor del flete (BRL)",
    "payment_value": "Valor pagado (BRL)", "product_weight_g": "Peso total (g)",
    "product_volume_cm3": "Volumen total (cm³)", "distance_km": "Distancia cliente-vendedor (km)",
    "seller_n_orders": "Pedidos históricos del vendedor", "approval_hours": "Horas hasta aprobación",
    "product_description_length": "Longitud de la descripción", "n_items": "N.º de ítems",
    "n_sellers": "N.º de vendedores", "n_products": "N.º de productos distintos",
    "payment_installments": "Cuotas", "n_payment_methods": "Medios de pago",
    "product_photos_qty": "Fotos del producto", "carrier_days": "Días hasta transportadora",
    "shipping_days": "Días en tránsito", "estimated_days": "Días prometidos",
    "delivery_days": "Días reales de entrega", "delay_days": "Retraso vs. promesa (días)",
    "freight_ratio": "Flete / total", "purchase_hour": "Hora de compra",
    "purchase_weekday": "Día de la semana", "purchase_month": "Mes de compra",
    "is_late": "Entrega tardía", "same_state": "Mismo estado", "multi_seller": "Varios vendedores",
    "category": "Categoría", "payment_type": "Medio de pago",
    "customer_state": "Estado del cliente", "seller_state": "Estado del vendedor",
}


def _log1p_clip(x):
    return np.log1p(np.clip(x, 0, None))


def build_preprocessor(scale: bool = True) -> ColumnTransformer:
    """scale=True: log1p + estandarización + one-hot (Regresión Logística y MLP).
    scale=False: imputación + one-hot sin escalar (modelos de árboles)."""
    skew_steps = [("imp", SimpleImputer(strategy="median"))]
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        skew_steps += [("log", FunctionTransformer(_log1p_clip, feature_names_out="one-to-one")),
                       ("sc", StandardScaler())]
        num_steps += [("sc", StandardScaler())]
    return ColumnTransformer(
        [
            ("skew", Pipeline(skew_steps), SKEWED),
            ("num", Pipeline(num_steps), NUMERIC),
            ("bin", "passthrough", BINARY),
            ("cat", Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False)),
            ]), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )
