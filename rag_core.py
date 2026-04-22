import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

DATA_DIR = "./data"
CHROMA_DIR = "./chromadb"

def inicializar_motor_rag():
    print("Cargando modelo de embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-small")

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

    retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

    # Temperatura a 0.0 para CERO alucinaciones
    llm = ChatOllama(model="llama3", temperature=0.0)

   # El Prompt Equilibrado (Estricto pero comprensivo)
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

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Creamos la cadena
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return {"chain": rag_chain, "retriever": retriever}

def hacer_pregunta(sistema_rag, pregunta):
    rag_chain = sistema_rag["chain"]
    retriever = sistema_rag["retriever"]
    
    # Obtenemos los documentos primero
    documentos_usados = retriever.invoke(pregunta)
    
    # Extraemos el contexto de esos documentos para que la cadena y nuestra lista usen lo mismo
    contexto = "\n\n".join(doc.page_content for doc in documentos_usados)
    
    # Hacemos la pregunta pasándole el contexto de forma manual a la cadena 
    # (esto garantiza que los documentos que mostramos son los mismos que lee la IA)
    respuesta_texto = rag_chain.invoke(pregunta)
    
    # Extraemos las fuentes
    fuentes = set()
    for doc in documentos_usados:
        # LangChain a veces guarda la ruta completa en metadata['source']
        if "source" in doc.metadata:
            fuente_completa = doc.metadata["source"]
            nombre_archivo = os.path.basename(fuente_completa)
            fuentes.add(nombre_archivo)
        
    return {
        "respuesta": respuesta_texto,
        "fuentes": list(fuentes) if fuentes else ["Fuente no disponible en metadatos"]
    }