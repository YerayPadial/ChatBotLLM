import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
# IMPORTACIONES MODERNAS (AQUÍ ESTABA EL PROBLEMA)
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Rutas de las carpetas que creamos
DATA_DIR = "./data"
CHROMA_DIR = "./chromadb"

def inicializar_motor_rag():
    """Inicializa la base de datos vectorial y devuelve la cadena de consulta."""
    
    # 1. Definir el modelo de embeddings (Buscador multilingüe)
    print("Cargando modelo de embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-small")

    # 2. Comprobar si la base de datos ya existe
    if not os.path.exists(CHROMA_DIR) or not os.listdir(CHROMA_DIR):
        print("Base de datos vacía. Procesando los archivos .txt de Marvel...")
        
        # Cargar TODOS los txt de la carpeta data
        loader = DirectoryLoader(DATA_DIR, glob="**/*.txt", loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'})
        documentos = loader.load()
        
        # Fragmentar los textos (Chunks)
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        fragmentos = text_splitter.split_documents(documentos)
        
        # Crear la matriz matemática y guardarla en chromadb/
        vectorstore = Chroma.from_documents(
            documents=fragmentos, 
            embedding=embeddings, 
            persist_directory=CHROMA_DIR
        )
        print(f"Base de datos creada con {len(fragmentos)} fragmentos.")
    else:
        print("Cargando base de datos existente desde la carpeta chromadb...")
        vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)

    # 3. Configurar el recuperador (Trae los 3 fragmentos más relevantes)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 4. Conectar con el "Cerebro" (Llama 3 vía Ollama)
    print("Conectando con Llama 3...")
    llm = ChatOllama(model="llama3", temperature=0.1)

    # 5. El Prompt Mágico
    system_prompt = (
        "Eres un experto analista del Universo Marvel. "
        "Usa ÚNICAMENTE los siguientes fragmentos de contexto recuperados para responder a la pregunta. "
        "Si la respuesta no está en el contexto, di claramente: 'Lo siento, no encuentro esa información en mis archivos de la base de datos.' "
        "No inventes datos. Responde siempre en español de forma clara, profesional y estructurada.\n\n"
        "Contexto recuperado:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}"), # Cambiado de input a question para el estándar moderno
    ])

    # Función para formatear los documentos recuperados en un solo texto
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # 6. CREACIÓN DE LA CADENA (MÉTODO MODERNO CON LCEL)
    # Esto reemplaza el antiguo create_retrieval_chain que daba error
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    # Devolvemos tanto la cadena como el recuperador (para poder sacar las fuentes luego)
    return {"chain": rag_chain, "retriever": retriever}

def hacer_pregunta(sistema_rag, pregunta):
    """Función que llamaremos desde la interfaz gráfica (app.py)"""
    rag_chain = sistema_rag["chain"]
    retriever = sistema_rag["retriever"]
    
    # 1. Obtener la respuesta generada
    respuesta_texto = rag_chain.invoke(pregunta)
    
    # 2. Obtener los documentos exactos que usó para sacar las fuentes
    documentos_usados = retriever.invoke(pregunta)
    
    # Extraer las fuentes únicas
    fuentes = set()
    for doc in documentos_usados:
        fuente_completa = doc.metadata.get("source", "Desconocida")
        nombre_archivo = os.path.basename(fuente_completa)
        fuentes.add(nombre_archivo)
        
    return {
        "respuesta": respuesta_texto,
        "fuentes": list(fuentes)
    }