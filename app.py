import streamlit as st
from rag_core import inicializar_motor_rag, hacer_pregunta

# 1. Configuración visual de la página
st.set_page_config(page_title="Base de Datos S.H.I.E.L.D.", page_icon="🛡️", layout="centered")
st.title("🛡️ Asistente de S.H.I.E.L.D.")
st.markdown("Consulta los archivos clasificados sobre el Universo Marvel, los Acuerdos de Sokovia y los Vengadores.")

# 2. Cargar el motor RAG en la caché para que no se reinicie con cada pregunta
@st.cache_resource(show_spinner="Cargando base de datos vectorial y conectando con Llama 3...")
def iniciar_sistema():
    return inicializar_motor_rag()

rag_chain = iniciar_sistema()

# 3. Inicializar el historial de chat en la memoria de la sesión
if "mensajes" not in st.session_state:
    st.session_state.mensajes = []

# Mostrar el historial de mensajes en pantalla
for mensaje in st.session_state.mensajes:
    with st.chat_message(mensaje["rol"]):
        st.markdown(mensaje["contenido"])

# 4. Caja de texto para que el usuario pregunte
pregunta_usuario = st.chat_input("Escribe tu pregunta sobre Marvel aquí...")

if pregunta_usuario:
    # Mostrar la pregunta del usuario
    with st.chat_message("user"):
        st.markdown(pregunta_usuario)
    
    # Guardar la pregunta en el historial
    st.session_state.mensajes.append({"rol": "user", "contenido": pregunta_usuario})

    # Generar y mostrar la respuesta de la IA
    with st.chat_message("assistant"):
        with st.spinner("Buscando en los archivos clasificados..."):
            # Llamamos a la función que creaste en rag_core.py
            resultado = hacer_pregunta(rag_chain, pregunta_usuario)
            
            respuesta_texto = resultado["respuesta"]
            fuentes = resultado["fuentes"]
            
            # Formatear la respuesta para incluir las fuentes al final
            respuesta_formateada = f"{respuesta_texto}\n\n---\n**📚 Fuentes consultadas:**\n"
            for f in fuentes:
                respuesta_formateada += f"- `{f}`\n"
            
            st.markdown(respuesta_formateada)
            
    # Guardar la respuesta en el historial
    st.session_state.mensajes.append({"rol": "assistant", "contenido": respuesta_formateada})