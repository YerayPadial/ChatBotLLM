import streamlit as st
import json
import os
from rag_core import inicializar_motor_rag, hacer_pregunta

ARCHIVO_HISTORIAL = "historial_chat.json"

# Funcion que carga el historial de mensajes desde un archivo json
def cargar_historial():
    """Lee el historial guardado en el disco duro."""
    if os.path.exists(ARCHIVO_HISTORIAL):
        with open(ARCHIVO_HISTORIAL, "r", encoding="utf-8") as archivo:
            return json.load(archivo)
    return []

# Funcion que guarda el historial de mensajes en un archivo json
def guardar_historial(mensajes):
    """Guarda la lista de mensajes en el disco duro."""
    with open(ARCHIVO_HISTORIAL, "w", encoding="utf-8") as archivo:
        json.dump(mensajes, archivo, ensure_ascii=False, indent=4)

# 1. Configuración visual de la página
st.set_page_config(page_title="Archivo S.H.I.E.L.D. - Modo Táctico", page_icon="🦅", layout="centered")

# --- INYECCIÓN DE CSS  ---
st.markdown("""
<style>
    /* Forzar fondo oscuro profundo */
    .stApp, [data-testid="stAppViewContainer"] {
        background-color: #0E1117 !important; /* Gris oscuro casi negro */
    }

    /* Barra lateral táctica */
    [data-testid="stSidebar"] {
        background-color: #161A22 !important;
        border-right: 1px solid #C5A028 !important;
    }

    /* Asegurar que el texto general sea claro */
    p, span, div, li, label {
        color: #E0E0E0 !important; /* Gris claro */
    }

    /* Títulos en Dorado Táctico */
    h1, h2, h3 {
        color: #C5A028 !important;
    }

    /* ------------------------------------------- */
    /* DISEÑO DEL CHAT (Cajas de mensajes)         */
    /* ------------------------------------------- */
    [data-testid="stChatMessage"] {
        background-color: #1E232F !important; /* Gris azulado oscuro */
        border: 1px solid #3A4254 !important; /* Borde sutil */
        border-radius: 8px !important;
        padding: 15px !important;
        margin-bottom: 10px !important;
    }
    
    /* Distinguir los mensajes del usuario */
    [data-testid="stChatMessage"]:nth-child(even) {
        border-left: 4px solid #C5A028 !important; /* Acento dorado para la IA */
    }
    [data-testid="stChatMessage"]:nth-child(odd) {
         border-left: 4px solid #4A5568 !important; /* Acento gris para el usuario */
    }

    /* ------------------------------------------- */
    /* CAJA DE TEXTO (Donde el usuario escribe)    */
    /* ------------------------------------------- */
    [data-testid="stChatInput"] {
        background-color: #161A22 !important;
        border: 1px solid #C5A028 !important;
        border-radius: 8px !important;
    }
    /* Texto brillante al escribir */
    [data-testid="stChatInput"] textarea {
        color: #FFFFFF !important;
        background-color: #161A22 !important;
    }

    /* ------------------------------------------- */
    /* BOTONES (Dorado sobre oscuro)               */
    /* ------------------------------------------- */
    .stButton>button {
        background-color: transparent !important; 
        color: #C5A028 !important;
        border-radius: 4px !important;
        border: 1px solid #C5A028 !important;
        font-weight: bold !important;
        text-transform: uppercase !important;
        letter-spacing: 1px !important;
        width: 100% !important;
        transition: all 0.3s ease !important;
    }
    .stButton>button:hover {
        background-color: #C5A028 !important;
        color: #0E1117 !important;
        box-shadow: 0px 0px 10px rgba(197, 160, 40, 0.5) !important;
    }

    /* ------------------------------------------- */
    /* CAJA DE FUENTES                             */
    /* ------------------------------------------- */
    .fuentes-shield {
        background-color: rgba(197, 160, 40, 0.05) !important; /* Fondo translúcido dorado */
        border-left: 4px solid #C5A028 !important;
        padding: 15px !important;
        border-radius: 4px !important;
        font-family: 'Courier New', Courier, monospace !important;
        margin-top: 20px !important;
    }
    .fuentes-titulo {
        color: #C5A028 !important;
        font-weight: bold !important; 
        text-transform: uppercase !important;
        font-size: 0.9em !important;
        display: block !important;
        margin-bottom: 8px !important;
        border-bottom: 1px solid rgba(197, 160, 40, 0.3) !important;
        padding-bottom: 5px !important;
    }
    /* Etiquetas de código dentro de las fuentes */
    code {
        color: #D4AF37 !important;
        background-color: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(197, 160, 40, 0.3) !important;
        border-radius: 3px !important;
        padding: 2px 4px !important;
    }
</style>
""", unsafe_allow_html=True)

# Encabezado principal
st.markdown("<h1 style='text-align: center; letter-spacing: 5px;'>S.H.I.E.L.D. ARCHIVES</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; font-family: monospace; letter-spacing: 2px; color: #718096 !important;'>ACCESO RESTRINGIDO - MODO TÁCTICO</p>", unsafe_allow_html=True)
st.divider()

# Barra lateral
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/1/1a/Captain_America_Shield.svg/960px-Captain_America_Shield.svg.png", use_container_width=True)
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<h3 style='color: #C5A028 !important;'>SISTEMAS ONLINE</h3>", unsafe_allow_html=True)
    st.markdown("**Nódulo:** `WAKANDA-01`")
    st.markdown("**Seguridad:** `MÁXIMA`")
    st.markdown("---")
    
    # Boton que elimine el historial y borre los datos del archivo json
    if st.button("ELIMINAR REGISTROS"):
        st.session_state.mensajes = []
        guardar_historial([]) 
        st.rerun()

# Inicializar el motor RAG
@st.cache_resource(show_spinner=False)
def obtener_motor_rag():
    return inicializar_motor_rag()

with st.spinner("Desencriptando red neuronal..."):
    rag_system = obtener_motor_rag()

# Gestionar el historial de mensajes
if "mensajes" not in st.session_state:
    st.session_state.mensajes = cargar_historial()

# Diccionario para los emojis
AVATARES = {"user": "🕵️‍♂️", "assistant": "🦅"}

# Mostrar los mensajes anteriores
for mensaje in st.session_state.mensajes:
    with st.chat_message(mensaje["role"], avatar=AVATARES.get(mensaje["role"])):
        st.markdown(mensaje["content"], unsafe_allow_html=True)

# Entrada del usuario
pregunta_usuario = st.chat_input("Introduzca comando...")

# Procesar la pregunta del usuario
if pregunta_usuario:
    with st.chat_message("user", avatar="🕵️‍♂️"):
        st.markdown(pregunta_usuario)
    
    # Guardo el mensaje del usuario en el historial antes de procesar la respuesta
    st.session_state.mensajes.append({"role": "user", "content": pregunta_usuario})
    guardar_historial(st.session_state.mensajes)

    with st.chat_message("assistant", avatar="🦅"):
        with st.spinner("Analizando matrices..."):
            resultado = hacer_pregunta(rag_system, pregunta_usuario)
            
            # Extraigo las respuestas y fuentes del resultado
            respuesta_texto = resultado["respuesta"]
            fuentes = resultado["fuentes"]
            
            # Formato de fuentes
            fuentes_html = ""
            if fuentes and fuentes[0] != "Fuente no disponible en metadatos":
                lista_fuentes = "<br>".join([f"🔒 <code>{f}</code>" for f in fuentes])
                
                fuentes_html = f"<div class='fuentes-shield'><span class='fuentes-titulo'>ARCHIVOS DESENCRIPTADOS:</span><br>{lista_fuentes}</div>"
                
            # Combino la respuesta con las fuentes 
            respuesta_completa = f"{respuesta_texto}\n\n{fuentes_html}"
            st.markdown(respuesta_completa, unsafe_allow_html=True)
            
    # Guardo la respuesta completa con fuentes en el historial
    st.session_state.mensajes.append({"role": "assistant", "content": respuesta_completa})
    guardar_historial(st.session_state.mensajes)