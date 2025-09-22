import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from langsmith import Client
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langsmith.run_helpers import traceable


load_dotenv()
client = Client(api_key=os.getenv("LANGSMITH_API_KEY"))
print("✅ LangSmith listo")

openai_client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL")
)
print("✅ Cliente OpenAI GPT-4o listo")

with open("data/documentos.json", "r", encoding="utf-8") as f:
    documents = json.load(f)  # lista de strings
print(f"📚 {len(documents)} documentos cargados")

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-large",
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL")
)
print("✅ Embeddings listos")
vector_store = FAISS.from_texts(documents, embeddings)
print("✅ Vector store FAISS listo")

@traceable(name="Recuperacion de Documentos")
def simple_retrieval(query):
    docs = vector_store.similarity_search(query, k=3)
    return [doc.page_content for doc in docs]

@traceable(name="Generacion de Respuesta")
def generate_response(query, context):
    prompt = f"""Contexto:
{context}

Pregunta: {query}

Responde basándote únicamente en el contexto proporcionado."""
    
    response = openai_client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    return response.choices[0].message.content

@traceable(name="Pipeline RAG Completo")
def rag_pipeline(query):
    context_docs = simple_retrieval(query)
    context = "\n".join(context_docs)
    answer = generate_response(query, context)
    return {"answer": answer, "context": context_docs}


# Ejemplo de consulta
if __name__ == "__main__":
    resultado = rag_pipeline("¿Qué actividades organiza la municipalidad?")
    print("\n✅ Respuesta generada:")
    print(resultado["answer"])

if __name__ == "__main__":
    resultado = rag_pipeline("¿Hay deporte en la comunidad?")
    print("\n✅ Respuesta generada:")
    print(resultado["answer"])