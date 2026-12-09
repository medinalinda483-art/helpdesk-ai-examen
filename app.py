import streamlit as st
import tensorflow as tf
import numpy as np
import re

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎧"
)

@st.cache_resource
def cargar_modelo():
    return tf.keras.models.load_model(
        "modelo.keras", compile=False
    )

modelo = cargar_modelo()

categorias = [
    "Cambio de PIN",
    "Tarjeta comprometida",
    "Transferencia rechazada",
    "Actualizar datos personales",
    "Tipo de cambio"
]

departamentos = [
    "Soporte bancario",
    "Seguridad bancaria",
    "Transferencias",
    "Atención al cliente",
    "Operaciones financieras"
]

prioridades = [
    "Media",
    "Urgente",
    "Alta",
    "Media",
    "Baja"
]

respuestas = [
    "Estimado cliente, le recomendamos cambiar su PIN desde la aplicación bancaria oficial.",
    "Estimado cliente, bloquee su tarjeta inmediatamente y contacte al departamento de seguridad de su banco.",
    "Estimado cliente, su solicitud será remitida al departamento de transferencias para revisar el rechazo.",
    "Estimado cliente, puede solicitar la actualización de sus datos mediante los canales oficiales del banco.",
    "Estimado cliente, consulte el tipo de cambio vigente mediante los canales oficiales del banco."
]

st.title("🎧 HelpDesk AI")
st.subheader("Enrutador inteligente de tickets bancarios")

st.write(
    "Servicio de inteligencia artificial para clasificar "
    "solicitudes y dirigirlas al departamento correspondiente."
)

ticket = st.text_area(
    "Ingrese su solicitud en inglés:",
    placeholder="I need to change my PIN"
)

if st.button("Analizar solicitud", type="primary"):
    if not ticket.strip():
        st.warning("Ingrese una solicitud.")
    else:
        texto = re.sub(
            r"[^a-z0-9\s]", " ", ticket.lower()
        )
        texto = " ".join(texto.split())

        prediccion = modelo.predict(
            tf.constant([texto]), verbose=0
        )[0]

        indice = int(np.argmax(prediccion))

        st.success("Solicitud analizada correctamente")

        st.write("**Categoría:**", categorias[indice])
        st.write("**Departamento:**", departamentos[indice])
        st.write("**Prioridad sugerida:**", prioridades[indice])

        st.subheader("Respuesta sugerida")
        st.info(respuestas[indice])

st.caption(
    "Proyecto de Computación en la Nube | "
    "Linda Rosibel Medina Lanza | UTH"
)
st.caption(
    "Modelo experimental de cinco categorías. "
    "La prioridad se asigna mediante reglas."
)
