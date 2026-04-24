import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Rutas de datos y configuracion de ChromaDb osea la bd de vectores donde almaceno los embeddings de mis documentos
DATA_DIR = "./data"
CHROMA_DIR = "./chromadb"

# Funcion para iniciar el motor RAG, que se encarga de cargar o crear la bd de vectores, configurar el modelo de lenguaje y el prompt que uso para responder a las preguntas.
# Devuelve un diccionario con la cadena rag y el retriever para obtener los documentos relevantes. 
# La cadena se encarga de formatear la pregunta con el contexto obtenido y generar la respuesta usando el modelo de lenguaje.
def inicializar_motor_rag():
    print("Cargando modelo de embeddings...")
    # Uso el modelo multilingüe e5-small de HuggingFace, que es ligero y eficiente para tareas de RAG
    embeddings = HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-small")

    # Verifico si la base de datos de vectores ya existe y tiene datos. Si no, la creo procesando los archivos .txt de Marvel.
    if not os.path.exists(CHROMA_DIR) or not os.listdir(CHROMA_DIR):
        print("Base de datos vacía. Procesando los archivos .txt de Marvel...")
        loader = DirectoryLoader(DATA_DIR, glob="**/*.txt", loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'})
        documentos = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        fragmentos = text_splitter.split_documents(documentos)
        vectorstore = Chroma.from_documents(documents=fragmentos, embedding=embeddings, persist_directory=CHROMA_DIR)
        print(f"Base de datos creada con {len(fragmentos)} fragmentos.")
    else:
        print("Cargando base de datos existente...")
        vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
    # configuro el retriever para obtener los 10 documentos mas relevantes 
    retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

    # Modelo de lenguaje chatollama con temperatura 0 para respuestas basada en el contexto sin inventar nada
    llm = ChatOllama(model="llama3", temperature=0.0)

   # Establezco un Prompt Equilibrado (Estricto pero comprensivo)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Eres una IA de S.H.I.E.L.D. Tu misión es responder preguntas basándote ÚNICAMENTE en los documentos proporcionados."),
        ("human", """
Analiza el siguiente CONTEXTO CLASIFICADO para responder a la PREGUNTA.

REGLAS:
1. Si la información para responder está en el CONTEXTO, redacta una respuesta clara y profesional usando SÓLO esos datos.
2. Si la información NO está en el CONTEXTO, tienes PROHIBIDO usar tu conocimiento general. Debes responder textualmente: "La información solicitada no se encuentra en mis archivos actuales."
3. Si te piden comparar dos personajes, busca sus secciones de habilidades en el CONTEXTO y explica quién tiene ventaja en cada aspecto (fuerza, inteligencia, tecnología).

CONTEXTO CLASIFICADO:
{context}

PREGUNTA DEL USUARIO: {question}
""")
    ])
    # funcion que formatea el contexto rag para que la cadena lo use como entrada, ya que mi retriever devuelve una lista de documentos y esta espera un string 
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # creo la cadena rag que se encarga de formatear la pregunta con el contexto obtenido y generar la respuesta usando el modelo de lenguaje.
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    # devuelvo un diccionario con la cadena rag y el retriever para obtener los documentos relevantes.
    return {"chain": rag_chain, "retriever": retriever}

# Funcion para hacer una pregunta al motor RAG. Recibe el sistema RAG y la pregunta del usuario,
# obtiene los documentos relevantes, formatea el contexto, genera la respuesta y extrae las fuentes de los documentos usados.
def hacer_pregunta(sistema_rag, pregunta):
    rag_chain = sistema_rag["chain"]
    retriever = sistema_rag["retriever"]
    
    # obtengo los documentos primero
    documentos_usados = retriever.invoke(pregunta)
    
    # Extraigo el contexto de esos documentos para que la cadena y la lista usen lo mismo
    contexto = "\n\n".join(doc.page_content for doc in documentos_usados)
    
    # hago la pregunta pasándole el contexto de forma manual a la cadena 
    # (esto garantiza que los documentos que muestro son los mismos que lee la IA)
    respuesta_texto = rag_chain.invoke(pregunta)
    
    # Extraigo las fuentes
    fuentes = set()
    for doc in documentos_usados:
        # LangChain a veces guarda la ruta completa en metadata['source']
        if "source" in doc.metadata:
            fuente_completa = doc.metadata["source"]
            nombre_archivo = os.path.basename(fuente_completa)
            fuentes.add(nombre_archivo)
    # Si no hay metadata o no tiene 'source', agrego un mensaje genérico para controlar el caso
    return {
        "respuesta": respuesta_texto,
        "fuentes": list(fuentes) if fuentes else ["Fuente no disponible en metadatos"]
    }