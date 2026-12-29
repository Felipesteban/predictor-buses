import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import streamlit as st

st.set_page_config(page_title="Predictor de Fallas - Buses", page_icon="🚌")

st.title("🚌 Predictor de Fallas en Buses")
st.write(
    "Ingresa los datos operativos del bus para estimar su riesgo de falla"
    " próxima."
)


# Entrenamos el modelo una sola vez y lo guardamos en caché para que la web sea rápida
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

# Formulario interactivo
st.subheader("Datos actuales del bus")
id_bus = st.text_input("Patente o ID del Bus", "BUS-101")

col1, col2 = st.columns(2)
with col1:
    km = st.number_input("Km desde última mantención", 0, 50000, 12000, step=500)
    temp = st.slider("Temperatura refrigerante (°C)", 70.0, 115.0, 88.0, 0.5)
    voltaje = st.slider("Voltaje batería (V)", 20.0, 30.0, 26.5, 0.1)
with col2:
    presion = st.slider("Presión de aire / frenos (bar)", 4.0, 11.0, 8.5, 0.1)
    vibracion = st.slider("Índice de vibración motor (1 a 5)", 1.0, 5.0, 2.0, 0.1)

if st.button("Evaluar Riesgo de Falla", type="primary"):
    entrada = pd.DataFrame([{
        "km_desde_mantencion": km,
        "temp_refrigerante_c": temp,
        "voltaje_bateria_v": voltaje,
        "presion_aire_bar": presion,
        "vibracion_motor": vibracion,
    }])
    prob = modelo.predict_proba(entrada[features])[0][1] * 100

    st.divider()
    st.metric(
        label=f"Probabilidad de falla para {id_bus}", value=f"{prob:.1f} %"
    )

    if prob >= 70:
        st.error("🔴 ESTADO ROJO: Detener unidad y enviar a taller urgente.")
    elif prob >= 35:
        st.warning("🟡 ESTADO AMARILLO: Agendar revisión preventiva esta semana.")
    else:
        st.success("🟢 ESTADO VERDE: Bus operativo dentro de parámetros normales.")
