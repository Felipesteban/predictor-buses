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
            codigo_falla TEXT,
            nombre_falla TEXT NOT NULL,
            parametro TEXT NOT NULL,
            operador TEXT NOT NULL,
            umbral REAL NOT NULL,
            severidad TEXT NOT NULL,
            recomendacion TEXT
        )
    """)

    # Migración automática si la tabla ya existía sin la columna codigo_falla
    cur.execute("PRAGMA table_info(mantenedor_fallas)")
    columnas_existentes = [col[1] for col in cur.fetchall()]
    if "codigo_falla" not in columnas_existentes:
        cur.execute("ALTER TABLE mantenedor_fallas ADD COLUMN codigo_falla TEXT")
        conn.commit()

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
                "F-001",
                "Sobrecalentamiento de motor",
                "temp_refrigerante_c",
                ">",
                95.0,
                "Alta",
                "Revisar radiador, termostato y nivel de refrigerante.",
            ),
            (
                "F-002",
                "Baja presión de frenos neumáticos",
                "presion_aire_bar",
                "<",
                7.2,
                "Crítica",
                "Inspeccionar compresor, válvulas y posibles fugas de aire.",
            ),
            (
                "F-003",
                "Falla en sistema eléctrico / batería",
                "voltaje_bateria_v",
                "<",
                24.5,
                "Media",
                "Medir alternador y estado de carga de baterías.",
            ),
            (
                "F-004",
                "Mantención preventiva vencida",
                "km_desde_mantencion",
                ">",
                18000.0,
                "Media",
                "Programar cambio de aceite, filtros y revisión general.",
            ),
            (
                "F-005",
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
                codigo_falla, nombre_falla, parametro, operador, umbral, severidad, recomendacion
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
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

OPERADORES = [">", ">=", "<", "<="]
SEVERIDADES = ["Baja", "Media", "Alta", "Crítica"]


def evaluar_regla(valor, operador, umbral):
    if operador == ">":
        return valor > umbral
    if operador == ">=":
        return valor >= umbral
    if operador == "<":
        return valor < umbral
    if operador == "<=":
        return valor <= umbral
    return False


# ==========================================
# INTERFAZ CON PESTAÑAS
# ==========================================
st.title("🚌 Gestión y Predictor de Fallas en Buses")

tab_evaluar, tab_buses, tab_fallas = st.tabs([
    "🔍 Evaluar / Predecir Bus",
    "🚌 Registro de Buses",
    "⚙️ Mantenedor de Fallas",
])

# ------------------------------------------
# PESTAÑA 1: EVALUAR / PREDECIR BUS
# ------------------------------------------
with tab_evaluar:
    conn = get_conn()
    df_buses = pd.read_sql_query("SELECT * FROM buses ORDER BY patente", conn)
    df_fallas = pd.read_sql_query("SELECT * FROM mantenedor_fallas", conn)
    conn.close()

    if df_buses.empty:
        st.info(
            "Aún no hay buses registrados. Ve a la pestaña **Registro de Buses**"
            " para agregar el primero."
        )
    else:
        patente_sel = st.selectbox(
            "Selecciona un bus registrado para evaluar:",
            df_buses["patente"].tolist(),
        )
        bus = df_buses[df_buses["patente"] == patente_sel].iloc[0]

        st.markdown(f"### {bus['patente']} — *{bus['modelo']}*")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Km desde mantención", f"{int(bus['km_desde_mantencion']):,}")
        c2.metric("Temperatura", f"{bus['temp_refrigerante_c']} °C")
        c3.metric("Voltaje", f"{bus['voltaje_bateria_v']} V")
        c4.metric("Presión aire", f"{bus['presion_aire_bar']} bar")
        c5.metric("Vibración", f"{bus['vibracion_motor']}")

        entrada = pd.DataFrame([{col: bus[col] for col in features}])
        prob = modelo.predict_proba(entrada[features])[0][1] * 100

        st.divider()
        col_izq, col_der = st.columns([1, 2])
        with col_izq:
            if prob >= 70:
                msg_ia = (
                    "¡Alerta! Detecto alto riesgo de falla, mejor enviarlo a"
                    " taller."
                )
                color_borde = "#ef4444"
                fondo_msg = "#fef2f2"
            elif prob >= 35:
                msg_ia = "Ojo aquí: conviene agendar una revisión preventiva pronto."
                color_borde = "#f59e0b"
                fondo_msg = "#fffbeb"
            else:
                msg_ia = "Todo se ve en orden. El bus está operando con normalidad."
                color_borde = "#22c55e"
                fondo_msg = "#f0fdf4"

            st.markdown(
                f"""
                <style>
                @keyframes flotar-bot {{
                    0%, 100% {{ transform: translateY(0px) rotate(0deg); }}
                    50% {{ transform: translateY(-5px) rotate(6deg); }}
                }}
                .ia-box {{
                    display: flex;
                    align-items: center;
                    gap: 10px;
                    margin-bottom: 10px;
                    padding: 8px 12px;
                    border-radius: 12px;
                    border-left: 4px solid {color_borde};
                    background-color: {fondo_msg};
                    font-size: 0.85rem;
                    color: #1f2937;
                }}
                .ia-robot {{
                    font-size: 2rem;
                    display: inline-block;
                    animation: flotar-bot 1.8s ease-in-out infinite;
                }}
                </style>
                <div class="ia-box">
                    <span class="ia-robot">🤖</span>
                    <div><b>IA dice:</b> {msg_ia}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.metric("Probabilidad de falla (IA)", f"{prob:.1f} %")
            if prob >= 70:
                st.error("🔴 ESTADO ROJO: Enviar a taller urgente.")
            elif prob >= 35:
                st.warning("🟡 ESTADO AMARILLO: Agendar revisión preventiva.")
            else:
                st.success("🟢 ESTADO VERDE: Operativo normal.")

        with col_der:
            st.subheader("Posibles fallas detectadas (según tu Mantenedor)")
            alertas = []
            for _, regla in df_fallas.iterrows():
                val_bus = float(bus[regla["parametro"]])
                if evaluar_regla(
                    val_bus, regla["operador"], float(regla["umbral"])
                ):
                    alertas.append({
                        "Código Falla": regla["codigo_falla"] or "-",
                        "Falla": regla["nombre_falla"],
                        "Severidad": regla["severidad"],
                        "Detalle": (
                            f"{PARAMETROS_LABELS[regla['parametro']]} ="
                            f" {val_bus} ({regla['operador']}"
                            f" {regla['umbral']})"
                        ),
                        "Recomendación": regla["recomendacion"],
                    })

            if alertas:
                st.dataframe(
                    pd.DataFrame(alertas),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.success(
                    "No se activó ninguna regla del mantenedor para este bus."
                )

# ------------------------------------------
# PESTAÑA 2: REGISTRO DE BUSES (CREAR, EDITAR, ELIMINAR)
# ------------------------------------------
with tab_buses:
    st.subheader("Registrar nuevo bus")
    with st.form("form_nuevo_bus", clear_on_submit=True):
        col1, col2 = st.columns(2)
        with col1:
            patente = st.text_input("Patente o ID (ej. BUS-205)").strip().upper()
            modelo_bus = st.text_input("Marca / Modelo (ej. Mercedes-Benz O500)")
            km = st.number_input("Km desde última mantención", 0, 100000, 10000, 500)
            temp = st.number_input("Temperatura refrigerante (°C)", 50.0, 130.0, 88.0, 0.5)
        with col2:
            voltaje = st.number_input("Voltaje batería (V)", 10.0, 32.0, 26.5, 0.1)
            presion = st.number_input("Presión de aire / frenos (bar)", 0.0, 15.0, 8.5, 0.1)
            vibracion = st.number_input("Índice de vibración motor (1 a 5)", 0.0, 10.0, 2.0, 0.1)

        if st.form_submit_button("Guardar Bus", type="primary"):
            if not patente:
                st.error("Debes ingresar una patente o ID.")
            else:
                try:
                    conn = get_conn()
                    conn.execute(
                        """
                        INSERT INTO buses (
                            patente, modelo, km_desde_mantencion,
                            temp_refrigerante_c, voltaje_bateria_v,
                            presion_aire_bar, vibracion_motor
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            patente,
                            modelo_bus or "Sin especificar",
                            int(km),
                            float(temp),
                            float(voltaje),
                            float(presion),
                            float(vibracion),
                        ),
                    )
                    conn.commit()
                    conn.close()
                    st.success(f"Bus **{patente}** registrado correctamente.")
                    st.rerun()
                except sqlite3.IntegrityError:
                    st.error(f"Ya existe un bus con la patente **{patente}**.")

    st.divider()
    st.subheader("Flota registrada")
    conn = get_conn()
    df_buses_all = pd.read_sql_query("SELECT * FROM buses ORDER BY patente", conn)
    conn.close()

    # Mostrar tabla SIN la columna 'id'
    df_buses_vista = df_buses_all.drop(columns=["id"])
    st.dataframe(df_buses_vista, use_container_width=True, hide_index=True)

    if not df_buses_all.empty:
        st.divider()
        st.subheader("✏️ Editar bus existente")
        patente_edit_sel = st.selectbox(
            "Selecciona el bus que deseas editar:",
            df_buses_all["patente"].tolist(),
            key="edit_bus_select",
        )
        bus_actual = df_buses_all[
            df_buses_all["patente"] == patente_edit_sel
        ].iloc[0]

        with st.form(f"form_editar_bus_{int(bus_actual['id'])}"):
            ec1, ec2 = st.columns(2)
            with ec1:
                new_patente = (
                    st.text_input("Patente o ID", value=str(bus_actual["patente"]))
                    .strip()
                    .upper()
                )
                new_modelo = st.text_input(
                    "Marca / Modelo", value=str(bus_actual["modelo"])
                )
                new_km = st.number_input(
                    "Km desde última mantención",
                    0,
                    100000,
                    int(bus_actual["km_desde_mantencion"]),
                    500,
                )
                new_temp = st.number_input(
                    "Temperatura refrigerante (°C)",
                    50.0,
                    130.0,
                    float(bus_actual["temp_refrigerante_c"]),
                    0.5,
                )
            with ec2:
                new_voltaje = st.number_input(
                    "Voltaje batería (V)",
                    10.0,
                    32.0,
                    float(bus_actual["voltaje_bateria_v"]),
                    0.1,
                )
                new_presion = st.number_input(
                    "Presión de aire / frenos (bar)",
                    0.0,
                    15.0,
                    float(bus_actual["presion_aire_bar"]),
                    0.1,
                )
                new_vibracion = st.number_input(
                    "Índice de vibración motor (1 a 5)",
                    0.0,
                    10.0,
                    float(bus_actual["vibracion_motor"]),
                    0.1,
                )

            if st.form_submit_button("Guardar Cambios", type="primary"):
                if not new_patente:
                    st.error("La patente o ID no puede estar vacía.")
                else:
                    try:
                        conn = get_conn()
                        conn.execute(
                            """
                            UPDATE buses
                            SET patente = ?,
                                modelo = ?,
                                km_desde_mantencion = ?,
                                temp_refrigerante_c = ?,
                                voltaje_bateria_v = ?,
                                presion_aire_bar = ?,
                                vibracion_motor = ?
                            WHERE id = ?
                            """,
                            (
                                new_patente,
                                new_modelo.strip() or "Sin especificar",
                                int(new_km),
                                float(new_temp),
                                float(new_voltaje),
                                float(new_presion),
                                float(new_vibracion),
                                int(bus_actual["id"]),
                            ),
                        )
                        conn.commit()
                        conn.close()
                        st.success(
                            f"Bus **{new_patente}** actualizado correctamente."
                        )
                        st.rerun()
                    except sqlite3.IntegrityError:
                        st.error(
                            f"Ya existe otro bus con la patente **{new_patente}**."
                        )

        st.divider()
        st.subheader("🗑️ Eliminar bus")
        col_del, _ = st.columns([1, 2])
        with col_del:
            bus_del = st.selectbox(
                "Selecciona un bus para eliminar",
                df_buses_all["patente"].tolist(),
                key="del_bus_select",
            )
            if st.button("Eliminar Bus Seleccionado"):
                conn = get_conn()
                conn.execute("DELETE FROM buses WHERE patente = ?", (bus_del,))
                conn.commit()
                conn.close()
                st.rerun()

# ------------------------------------------
# PESTAÑA 3: MANTENEDOR DE FALLAS (CREAR, EDITAR, ELIMINAR)
# ------------------------------------------
with tab_fallas:
    st.subheader("Configurar nueva regla de falla")
    with st.form("form_nueva_falla", clear_on_submit=True):
        c1, c2 = st.columns(2)
        with c1:
            codigo_falla = st.text_input("Código falla (ej. F-006)").strip().upper()
            nombre_falla = st.text_input("Nombre de la falla (ej. Fuga de refrigerante)")
            parametro = st.selectbox(
                "Parámetro que la activa",
                options=list(PARAMETROS_LABELS.keys()),
                format_func=lambda k: PARAMETROS_LABELS[k],
            )
            operador = st.selectbox("Condición", OPERADORES)
        with c2:
            umbral = st.number_input("Valor umbral", value=95.0, step=0.5)
            severidad = st.selectbox("Severidad", SEVERIDADES)
            recomendacion = st.text_input("Recomendación para el taller")

        if st.form_submit_button("Agregar Falla al Mantenedor", type="primary"):
            if not codigo_falla or not nombre_falla.strip():
                st.error("Debes escribir el código y el nombre de la falla.")
            else:
                conn = get_conn()
                conn.execute(
                    """
                    INSERT INTO mantenedor_fallas (
                        codigo_falla, nombre_falla, parametro, operador, umbral, severidad, recomendacion
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        codigo_falla,
                        nombre_falla.strip(),
                        parametro,
                        operador,
                        float(umbral),
                        severidad,
                        recomendacion.strip(),
                    ),
                )
                conn.commit()
                conn.close()
                st.success(f"Falla **{codigo_falla} - {nombre_falla}** agregada al mantenedor.")
                st.rerun()

    st.divider()
    st.subheader("Tabla de fallas configuradas")
    conn = get_conn()
    df_fallas_all = pd.read_sql_query("SELECT * FROM mantenedor_fallas", conn)
    conn.close()

    # Mostrar tabla SIN la columna 'id'
    df_fallas_vista = df_fallas_all.drop(columns=["id"])
    st.dataframe(df_fallas_vista, use_container_width=True, hide_index=True)

    if not df_fallas_all.empty:
        opciones_fallas = {
            f"{row['codigo_falla'] or 'Sin código'} — {row['nombre_falla']}": int(row["id"])
            for _, row in df_fallas_all.iterrows()
        }

        st.divider()
        st.subheader("✏️ Editar regla de falla existente")
        falla_edit_label = st.selectbox(
            "Selecciona la regla que deseas editar:",
            list(opciones_fallas.keys()),
            key="edit_falla_select",
        )
        id_a_editar = opciones_fallas[falla_edit_label]
        falla_actual = df_fallas_all[df_fallas_all["id"] == id_a_editar].iloc[0]

        lista_params = list(PARAMETROS_LABELS.keys())
        idx_param = lista_params.index(falla_actual["parametro"]) if falla_actual["parametro"] in lista_params else 0
        idx_op = OPERADORES.index(falla_actual["operador"]) if falla_actual["operador"] in OPERADORES else 0
        idx_sev = SEVERIDADES.index(falla_actual["severidad"]) if falla_actual["severidad"] in SEVERIDADES else 0

        with st.form(f"form_editar_falla_{id_a_editar}"):
            fc1, fc2 = st.columns(2)
            with fc1:
                edit_codigo = (
                    st.text_input("Código falla", value=str(falla_actual["codigo_falla"] or ""))
                    .strip()
                    .upper()
                )
                edit_nombre = st.text_input(
                    "Nombre de la falla", value=str(falla_actual["nombre_falla"])
                )
                edit_parametro = st.selectbox(
                    "Parámetro que la activa",
                    options=lista_params,
                    index=idx_param,
                    format_func=lambda k: PARAMETROS_LABELS[k],
                )
                edit_operador = st.selectbox("Condición", OPERADORES, index=idx_op)
            with fc2:
                edit_umbral = st.number_input(
                    "Valor umbral", value=float(falla_actual["umbral"]), step=0.5
                )
                edit_severidad = st.selectbox("Severidad", SEVERIDADES, index=idx_sev)
                edit_recomendacion = st.text_input(
                    "Recomendación para el taller",
                    value=str(falla_actual["recomendacion"] or ""),
                )

            if st.form_submit_button("Guardar Cambios en Regla", type="primary"):
                if not edit_codigo or not edit_nombre.strip():
                    st.error("El código y el nombre de la falla no pueden estar vacíos.")
                else:
                    conn = get_conn()
                    conn.execute(
                        """
                        UPDATE mantenedor_fallas
                        SET codigo_falla = ?,
                            nombre_falla = ?,
                            parametro = ?,
                            operador = ?,
                            umbral = ?,
                            severidad = ?,
                            recomendacion = ?
                        WHERE id = ?
                        """,
                        (
                            edit_codigo,
                            edit_nombre.strip(),
                            edit_parametro,
                            edit_operador,
                            float(edit_umbral),
                            edit_severidad,
                            edit_recomendacion.strip(),
                            id_a_editar,
                        ),
                    )
                    conn.commit()
                    conn.close()
                    st.success(f"Regla **{edit_codigo} - {edit_nombre}** actualizada correctamente.")
                    st.rerun()

        st.divider()
        st.subheader("🗑️ Eliminar regla de falla")
        col_fdel, _ = st.columns([1, 2])
        with col_fdel:
            falla_del_label = st.selectbox(
                "Selecciona una regla para eliminar",
                list(opciones_fallas.keys()),
                key="del_falla_select",
            )
            if st.button("Eliminar Regla Seleccionada"):
                id_a_eliminar = opciones_fallas[falla_del_label]
                conn = get_conn()
                conn.execute("DELETE FROM mantenedor_fallas WHERE id = ?", (id_a_eliminar,))
                conn.commit()
                conn.close()
                st.rerun()
