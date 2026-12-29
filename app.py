import sqlite3
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import streamlit as st

st.set_page_config(
    page_title="Gestión y Predictor de Fallas - Buses",
    page_icon="🚌",
    layout="wide",
)

DB_PATH = "flota_buses.db"


# ==========================================
# BASE DE DATOS (SQLITE)
# ==========================================
def get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db():
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS buses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patente TEXT UNIQUE NOT NULL,
            modelo TEXT,
            km_desde_mantencion INTEGER,
            temp_refrigerante_c REAL,
            voltaje_bateria_v REAL,
            presion_aire_bar REAL,
            vibracion_motor REAL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS mantenedor_fallas (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nombre_falla TEXT NOT NULL,
            parametro TEXT NOT NULL,
            operador TEXT NOT NULL,
            umbral REAL NOT NULL,
            severidad TEXT NOT NULL,
            recomendacion TEXT
        )
    """)

    cur.execute("SELECT COUNT(*) FROM buses")
    if cur.fetchone()[0] == 0:
        buses_demo = [
            ("BUS-101", "Mercedes-Benz O500", 6500, 87.0, 27.1, 8.6, 1.8),
            ("BUS-114", "Scania K360", 19500, 94.0, 25.0, 7.8, 2.9),
            ("BUS-129", "Volvo B450R", 22000, 101.5, 23.8, 6.9, 3.8),
        ]
        cur.executemany(
            """
            INSERT INTO buses (
                patente, modelo, km_desde_mantencion, temp_refrigerante_c,
                voltaje_bateria_v, presion_aire_bar, vibracion_motor
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            buses_demo,
        )

    cur.execute("SELECT COUNT(*) FROM mantenedor_fallas")
    if cur.fetchone()[0] == 0:
        fallas_demo = [
            (
                "Sobrecalentamiento de motor",
                "temp_refrigerante_c",
                ">",
                95.0,
                "Alta",
                "Revisar radiador, termostato y nivel de refrigerante.",
            ),
            (
                "Baja presión de frenos neumáticos",
                "presion_aire_bar",
                "<",
                7.2,
                "Crítica",
                "Inspeccionar compresor, válvulas y posibles fugas de aire.",
            ),
            (
                "Falla en sistema eléctrico / batería",
                "voltaje_bateria_v",
                "<",
                24.5,
                "Media",
                "Medir alternador y estado de carga de baterías.",
            ),
            (
                "Mantención preventiva vencida",
                "km_desde_mantencion",
                ">",
                18000.0,
                "Media",
                "Programar cambio de aceite, filtros y revisión general.",
            ),
            (
                "Vibración anormal en motor/soportes",
                "vibracion_motor",
                ">",
                3.2,
                "Alta",
                "Revisar soportes de motor, inyectores y alineación.",
            ),
        ]
        cur.executemany(
            """
            INSERT INTO mantenedor_fallas (
                nombre_falla, parametro, operador, umbral, severidad, recomendacion
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            fallas_demo,
        )

    conn.commit()
    conn.close()


init_db()


# ==========================================
# MODELO PREDICTIVO (IA)
# ==========================================
@st.cache_resource
def entrenar_modelo():
    np.random.seed(42)
    n = 2000
    df = pd.DataFrame({
        "km_desde_mantencion": np.random.randint(500, 25000, n),
        "temp_refrigerante_c": np.random.normal(88, 6, n),
        "voltaje_bateria_v": np.random.normal(26.5, 1.2, n),
        "presion_aire_bar": np.random.normal(8.5, 0.8, n),
        "vibracion_motor": np.random.normal(2.0, 0.7, n),
    })
    score = (
        (df["km_desde_mantencion"] > 18000).astype(int) * 2.0
        + (df["temp_refrigerante_c"] > 96).astype(int) * 2.5
        + (df["voltaje_bateria_v"] < 24.5).astype(int) * 2.0
        + (df["presion_aire_bar"] < 7.2).astype(int) * 3.0
        + (df["vibracion_motor"] > 3.2).astype(int) * 2.0
        + np.random.normal(0, 0.8, n)
    )
    df["falla"] = (score >= 3.5).astype(int)
    features = [
        "km_desde_mantencion",
        "temp_refrigerante_c",
        "voltaje_bateria_v",
        "presion_aire_bar",
        "vibracion_motor",
    ]
    modelo = RandomForestClassifier(
        n_estimators=100, max_depth=8, class_weight="balanced", random_state=42
    )
    modelo.fit(df[features], df["falla"])
    return modelo, features


modelo, features = entrenar_modelo()

PARAMETROS_LABELS = {
    "km_desde_mantencion": "Km desde mantención",
    "temp_refrigerante_c": "Temperatura refrigerante (°C)",
    "voltaje_bateria_v": "Voltaje batería (V)",
    "presion_aire_bar": "Presión de aire / frenos (bar)",
    "vibracion_motor": "Índice vibración motor (1 a 5)",
}


def evaluar_regla(valor, operador, umbral):
    if operador == ">":
        return valor > umbral
    if operador
